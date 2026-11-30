"""Print the recall tables and the timing table of candidates files.

    python -m period.score period/results/baselines_test_ZTF.parquet
    python -m period.score period/results/*.parquet --out period/results/summary.json

It reads any file in the format of ``period/io.py``: the baselines, and later
the candidates of our own model. Several files (for example the shards of a
job array, or a baselines file and a model file) are scored together. A
folder stands for the parquet files in it, so the pieces of a run that was
killed are scored with ``python -m period.score OUT.parquet.parts``.

Tables:
  1. recall at k per method, one block per tolerance
       strict@k  the true period is among the first k candidates
       ratio@k   also right when a candidate is the true period times a
                 small integer ratio (1/2, 2, 1/3, 3, 3/2, 2/3)
       day@k     also right when a candidate is a one-day sampling alias
     The last row of each block, "(random)", is the chance level: random
     candidates for the same stars, even in log period over the searched
     range. ratio@k and day@k accept many periods, so at the loose
     tolerances random guesses score high there (about 0.8 for ratio@10 at
     10 %). Read every number against this row.
  2. the same per class, at one tolerance
  3. how the first candidate relates to the true period (counts)
  4. timing: median and mean seconds per star, stars per second
  5. the grid limit: from which period on half a grid step is more than
     each tolerance, and how many stars have such a period
  6. (with --fold) how tight the fold at the first candidate is, compared
     with the fold at the catalogue period; this reads the light curves

The sparse test. When the rows carry an N (the column ``n_obs``, written by
``period.run_points`` and by the model), the tables are grouped by N instead:
  a. the first candidate against N, one row per method (strict / with ratios)
  b. recall at k per method and N, one block per tolerance, with the chance row
  c. the same per class, for the classes with the most stars
  d. with ``--points FILE``: the classical detection limit N_min of every row
     (``period/reference.py``), and the recall of every method on the rows
     with N < N_min and on the rows with N >= N_min
  e. timing
``--fig FILE.png`` draws table a (default with ``--out X.json``: ``X.png``).

Like for like. The sparse test is only fair when every method got the same
points. So, with ``--points FILE``:
  * every candidates file must have been made from this points file. The notes
    of a candidates file carry ``points_id``, a hash of the points it was made
    from; it is compared with the hash of FILE. Rows that are not in FILE, or
    that have another catalogue period, count as "other points" too. A file
    from other points STOPS the command (exit 2). So does a file with no
    ``points_id`` at all, because the same stars with another draw of the
    points would look the same; ``--allow-no-id`` accepts such a file with a
    NOTE. ``--mismatch skip`` leaves
    such a file out, makes the tables of the others and ends with exit 3;
    ``--mismatch keep`` scores it anyway.
  * every method should have a row for every (star, N) of FILE. A method with
    fewer rows gets a WARNING and its own counts; ``--common`` keeps only the
    (star, N) rows that every method has.
Without ``--points`` only the second check runs, against the rows of all
methods together.

    python -m period.score period/results/classical_test_ZTF.parquet \
        experiments/results/period_windows/model_enc_o3_ph_test_ZTF.parquet \
        --points experiments/results/period_windows/points_test_ZTF.parquet --out period/results/sparse.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from period import metrics
from period.io import read_candidates


def _methods(table) -> list[str]:
    return list(dict.fromkeys(table["method"]))


def recall_blocks(table, tols, ks) -> dict:
    return {f"{tol:g}": metrics.recall_table(table, tol=tol, ks=ks) for tol in tols}


def class_rows(table, tol: float, ks, field: str) -> list[dict]:
    methods = np.asarray(table["method"], dtype=object)
    cands = metrics.pad_candidates(table["periods"], max(ks))
    classes = np.asarray(table[field], dtype=object)
    rows = []
    for m in _methods(table):
        sel = methods == m
        for r in metrics.recall_at_k(cands[sel], table["period_true"][sel], classes[sel],
                                     ks=ks, tols=(tol,)):
            if r["group"] == "all":
                continue
            row = {"method": m, "class": r["group"] or "(none)", "n": r["n"]}
            row.update({key: r[key] for key in r if "@" in key})
            rows.append(row)
    # the chance level of each class: random candidates for the same stars
    stars = metrics.unique_stars(table)
    lo, hi = metrics.period_range(table)
    for r in metrics.chance_recall(table["period_true"][stars], classes[stars], ks=ks,
                                   tols=(tol,), p_min=lo, p_max=hi):
        if r["group"] == "all":
            continue
        row = {"method": metrics.RANDOM, "class": r["group"] or "(none)", "n": r["n"]}
        row.update({key: r[key] for key in r if "@" in key})
        rows.append(row)
    return rows


def relation_rows(table, tol: float) -> list[dict]:
    methods = np.asarray(table["method"], dtype=object)
    cands = metrics.pad_candidates(table["periods"], 1)
    rows = []
    for m in _methods(table):
        sel = methods == m
        rows.append({"method": m, **metrics.top1_relations(cands[sel], table["period_true"][sel], tol)})
    return rows


def timing_rows(table) -> list[dict]:
    methods = np.asarray(table["method"], dtype=object)
    seconds = table["seconds"]
    n_freq = np.asarray(table["n_freq"], dtype=np.float64)
    n_points = np.asarray(table["n_points"], dtype=np.float64)
    failed = np.array([bool(e) for e in table["error"]])
    warm: dict = {}
    for meta in table["file_meta"]:
        for m, s in (meta.get("warmup_seconds") or {}).items():
            warm.setdefault(m, []).append(s)
    rows = []
    for m in _methods(table):
        sel = (methods == m) & np.isfinite(seconds)
        s = seconds[sel]
        backends = sorted({b for b, keep in zip(table["backend"], sel) if keep and b})
        rows.append({
            "method": m,
            "backend": "/".join(backends) or "-",
            "stars": int(sel.sum()),
            "failed": int(failed[methods == m].sum()),
            "median_s": float(np.median(s)) if s.size else float("nan"),
            "mean_s": float(s.mean()) if s.size else float("nan"),
            "stars_per_s": float(s.size / s.sum()) if s.size and s.sum() > 0 else float("nan"),
            "warm_up_s": float(np.mean(warm[m])) if m in warm else float("nan"),
            "median_points": float(np.median(n_points[sel])) if s.size else float("nan"),
            "median_freq": float(np.median(n_freq[sel])) if s.size else float("nan"),
        })
    return rows


def grid_limit(table, tols) -> dict | None:
    """How coarse the grid is in period, compared with the tolerances.

    The grid is even in frequency with the step df. A candidate on the grid
    is then up to half a step from the true peak: a relative period error of
    ``P * df / 2``, which grows with the period. For each tolerance this
    gives the period above which half a step is more than the tolerance, and
    the number of stars with a longer catalogue period. The step of a row is
    worked out from its number of frequencies and the period range in the
    notes of the file. None when the files do not have these.
    """
    metas = [m for m in table["file_meta"] if m.get("p_min") and m.get("p_max")]
    n_freq = np.asarray(table["n_freq"], dtype=np.float64)
    if not metas or not (n_freq > 1).any():
        return None
    span = 1.0 / metas[0]["p_min"] - 1.0 / metas[0]["p_max"]
    refined = [m.get("refine") for m in metas]
    # one row per star: the first row of the star that has a grid
    seen, keep = set(), []
    for i, gid in enumerate(table["gaia_id"]):
        if gid not in seen and n_freq[i] > 1:
            seen.add(gid)
            keep.append(i)
    keep = np.asarray(keep)
    df = span / (n_freq[keep] - 1.0)
    half = table["period_true"][keep] * df / 2.0  # relative period error of half a step
    out = {"stars": int(keep.size), "median_step_cpd": float(np.median(df)),
           "refined": "yes" if all(refined) else "no" if not any(refined) else "some files",
           "rows": []}
    for tol in tols:
        out["rows"].append({"tolerance": f"{tol:.1%}",
                            "period_above_d": float(2.0 * tol / np.median(df)),
                            "stars_above": int(np.sum(half > tol))})
    return out


def fold_rows(table, root: str, split: str, surveys, n_bins: int = 10) -> list[dict]:
    """theta of the fold at the first candidate against theta at the catalogue period."""
    from period.data import iter_stars

    first: dict = {}
    for gid, m, periods in zip(table["gaia_id"], table["method"], table["periods"]):
        if periods:
            first.setdefault(gid, {})[m] = periods[0]
    per_method: dict = {m: [] for m in _methods(table)}
    for star in iter_stars(root, split, surveys):
        preds = first.get(star.gaia_id)
        if not preds:
            continue
        theta_true = metrics.phase_dispersion(star.bands, star.period, n_bins)["combined"]
        for m, p in preds.items():
            rep = metrics.fold_report(star.bands, p, n_bins=n_bins)
            per_method[m].append((rep["pred"], rep["pred_x2"], rep["pred_half"], theta_true))
    rows = []
    for m, values in per_method.items():
        v = np.asarray(values, dtype=np.float64).reshape(-1, 4)
        v = v[np.isfinite(v).all(axis=1)]
        if not v.size:
            continue
        rows.append({
            "method": m, "n": int(v.shape[0]),
            "theta_pred": float(np.median(v[:, 0])),
            "theta_pred_x2": float(np.median(v[:, 1])),
            "theta_pred_half": float(np.median(v[:, 2])),
            "theta_true": float(np.median(v[:, 3])),
            "as_tight": float(np.mean(v[:, 0] <= 1.05 * v[:, 3])),
        })
    return rows


# --- the sparse test: tables by N ----------------------------------------------


def n_labels(table) -> list[str]:
    """The N labels of the rows, in order: numbers, then "all". Empty when no row has one."""
    from period.points import n_obs_key

    return sorted({x for x in table.get("n_obs", []) if x}, key=n_obs_key)


def subset(table: dict, mask) -> dict:
    """The rows of a candidates table where ``mask`` is True."""
    mask = np.asarray(mask, dtype=bool)
    n = mask.size
    out = {}
    for key, col in table.items():
        if key == "file_meta" or len(col) != n:
            out[key] = col
        elif isinstance(col, np.ndarray):
            out[key] = col[mask]
        else:
            out[key] = [x for x, keep in zip(col, mask) if keep]
    return out


def by_n_rows(table, tol: float, ks) -> list[dict]:
    """Recall at k per (N, method); after the methods of each N, the chance row of the same stars."""
    labels = np.asarray(table["n_obs"], dtype=object)
    rows = []
    for label in n_labels(table):
        for r in metrics.recall_table(subset(table, labels == label), tol=tol, ks=ks):
            rows.append({"N": label, **r})
    return rows


def by_n_class_rows(table, tol: float, ks, field: str, top: int) -> list[dict]:
    """Recall at k per (class, N, method) for the ``top`` classes with the most stars."""
    classes = np.asarray(table[field], dtype=object)
    stars = metrics.unique_stars(table)
    names, counts = np.unique(classes[stars].astype(str), return_counts=True)
    rows = []
    for c in names[np.argsort(-counts, kind="stable")][:top]:
        for r in by_n_rows(subset(table, classes == c), tol, ks):
            rows.append({"class": c or "(none)", **r})
    return rows


def check_files(paths, points_path, allow_no_id: bool = False) -> dict:
    """Was every candidates file made from the points file ``points_path``?

    Returns ``{"points": path, "points_id": hash, "files": [one dict per given
    path]}``. A folder of pieces counts as one file. Per file:

        points_id   the hash in its notes ("" when it has none)
        same_id     True, False, or None when the file has no hash
        rows        its rows with an N
        not_in_points   rows whose (star, N) is not in the points file
        other_period    rows whose catalogue period is not the one of the points file
        problems    the reasons why the file is from other points, or cannot be
                    shown to be from these points (empty = fine). A file with
                    no hash is a problem unless ``allow_no_id``; then it is a note.
        notes       things that could not be checked, or that differ in a way
                    that matters less
    """
    import pyarrow.parquet as pq

    from period.io import expand_paths, read_meta
    from period.points import points_id

    want = points_id(points_path)
    ref = pq.read_table(str(points_path), columns=["gaia_id", "n_obs", "period_true"]).to_pydict()
    p_true = {(str(g), str(n)): p for g, n, p in zip(ref["gaia_id"], ref["n_obs"], ref["period_true"])}
    files = []
    for given in paths:
        ids, methods, n_rows, extra, other, old_rule = set(), [], 0, 0, 0, False
        for path in expand_paths([given]):
            meta = read_meta(path)
            ids.add(str(meta.get("points_id") or ""))
            old_rule |= "min_sep" in meta and not meta.get("min_rayleigh")
            names = pq.read_schema(str(path)).names
            cols = pq.read_table(str(path), columns=[c for c in ("gaia_id", "method", "period_true", "n_obs")
                                                     if c in names]).to_pydict()
            for i, (g, m, p) in enumerate(zip(cols["gaia_id"], cols["method"], cols["period_true"])):
                label = (cols["n_obs"][i] if "n_obs" in cols else "") or ""
                if m not in methods:
                    methods.append(m)
                if not label:
                    continue
                n_rows += 1
                q = p_true.get((str(g), str(label)))
                if q is None:
                    extra += 1
                elif p is None or abs(p - q) > 1e-9 * max(abs(q), 1.0):
                    other += 1
        known = sorted(i for i in ids if i)
        same = None if not known else (known == [want] and "" not in ids)
        problems, notes = [], []
        if known and known != [want]:
            problems.append(f"its notes say points_id {', '.join(known)}; the points file has {want}")
        if extra:
            problems.append(f"{extra} of its {n_rows} rows are for a (star, N) that is not in the points file")
        if other:
            problems.append(f"{other} of its {n_rows} rows have another catalogue period than the points file")
        if "" in ids and n_rows:
            text = ("no points_id in its notes (an older file, or another tool): only the stars, the N "
                    "and the catalogue periods of its rows could be compared with the points file")
            if allow_no_id:
                notes.append(text)
            else:  # the same stars with another draw of the points would pass the row check
                problems.append(text + ", so it cannot be shown that it was made from these points "
                                "(make the file again, or accept it with --allow-no-id)")
        if old_rule:
            notes.append("made without the Rayleigh floor between peaks (--min-rayleigh): its candidates after "
                         "the first can be closer together than the classical ones, so k > 1 favours it")
        files.append({"file": str(given), "methods": methods, "points_id": ", ".join(known), "same_id": same,
                      "rows": n_rows, "not_in_points": extra, "other_period": other, "problems": problems,
                      "notes": notes})
    return {"points": str(points_path), "points_id": want, "files": files}


def print_check(check: dict) -> list[dict]:
    """Print the result of :func:`check_files`. Returns the files with a problem."""
    bad = [f for f in check["files"] if f["problems"]]
    n_ok = sum(1 for f in check["files"] if f["same_id"] and not f["problems"])
    print(f"Like for like: points file {check['points']} (points_id {check['points_id']}). "
          f"{n_ok} of {len(check['files'])} candidates file(s) carry this points_id.")
    for f in check["files"]:
        for text in f["problems"]:
            print(f"WARNING: OTHER POINTS: {f['file']} ({', '.join(f['methods'])}): {text}.")
        for text in f["notes"]:
            print(f"NOTE: {f['file']} ({', '.join(f['methods'])}): {text}.")
    return bad


def row_check(table, reference: set | None = None) -> dict:
    """Does every method have the same (star, N) rows?

    ``reference``: the (star, N) pairs every method should have (the rows of
    the points file). None = the pairs of all methods together. Returns
    ``{"reference_rows", "same", "common_rows", "methods": [per method: rows,
    missing, twice, missing_by_n]}``. ``twice``: rows that repeat a (star, N)
    of the same method (a file given two times).
    """
    per: dict = {}
    twice: dict = {}
    for g, n, m in zip(table["gaia_id"], table["n_obs"], table["method"]):
        keys = per.setdefault(m, set())
        if (g, n) in keys:
            twice[m] = twice.get(m, 0) + 1
        keys.add((g, n))
    ref = set(reference) if reference is not None else set().union(*per.values()) if per else set()
    common = set(ref)
    rows = []
    for m, keys in per.items():
        common &= keys
        missing = ref - keys
        by_n: dict = {}
        for _, n in missing:
            by_n[n] = by_n.get(n, 0) + 1
        rows.append({"method": m, "rows": len(keys), "missing": len(missing), "twice": twice.get(m, 0),
                     "missing_by_n": by_n})
    same = all(r["missing"] == 0 and r["twice"] == 0 for r in rows)
    return {"reference_rows": len(ref), "same": same, "common_rows": len(common), "methods": rows,
            "common": common}


def pivot(rows: list[dict], keys=("strict@1", "ratio@1"), by: str = "N") -> list[dict]:
    """One row per method, one column per N; a cell is "strict@1/ratio@1"."""
    out: dict = {}
    for r in rows:
        cell = "/".join("-" if not np.isfinite(r[k]) else f"{r[k]:.2f}" for k in keys)
        out.setdefault(r["method"], {"method": r["method"]})[str(r[by])] = cell
    return list(out.values())


def limit_rows(table, limits: dict, tol: float, ks, key: str = "n_min") -> tuple[list[dict], list[dict]]:
    """Recall below and above the classical detection limit.

    ``limits``: ``{(gaia_id, n_obs): dict(n, n_min, ...)}`` from
    :func:`period.reference.detection_limits`. ``key``: which limit
    (``n_min`` or ``n_min_finite``: sigma is the reported error; with the
    ending ``_resid``: sigma is the scatter of the fit residuals). Returns ``(recall rows, count
    rows)``: recall per (side, method) with the chance row of each side, and
    per N how many (star, N) rows are below the limit, at or above it, or
    have no limit (too few points for the fit).
    """
    side = []
    for gid, label, n in zip(table["gaia_id"], table["n_obs"], table["n_points"]):
        lim = limits.get((gid, label))
        if lim is None or not lim[key] == lim[key]:  # no row in the points file, or NaN
            side.append("")
        else:
            side.append("N < N_min" if lim["n"] < lim[key] else "N >= N_min")
    side = np.asarray(side, dtype=object)
    recall = []
    for name in ("N < N_min", "N >= N_min"):
        if (side == name).any():
            for r in metrics.recall_table(subset(table, side == name), tol=tol, ks=ks):
                recall.append({"rows": name, **r})
    counts = []
    labels = n_labels(table)
    for label in labels + ["(every N)"]:
        lims = [v for (gid, lab), v in limits.items() if label == "(every N)" or lab == label]
        n_min = np.array([v[key] for v in lims], dtype=np.float64)
        n = np.array([v["n"] for v in lims], dtype=np.float64)
        ok = ~np.isnan(n_min)
        counts.append({
            "N": label, "rows": int(n.size), "below": int(np.sum(ok & (n < n_min))),
            "at_or_above": int(np.sum(ok & (n >= n_min))), "no_limit": int(np.sum(~ok)),
            "median_N_min": float(np.median(n_min[ok])) if ok.any() else float("nan"),
        })
    return recall, counts


#: Line colours in a fixed order (blue, orange, aqua, yellow, magenta, green, violet, red).
COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def draw_top1(rows: list[dict], path, tol: float) -> None:
    """The figure: recall of the first candidate against N, one line per method.

    Left: strict. Right: also right up to a small integer ratio. The grey
    dashed line is the chance row. More than eight methods: the colours
    start again with dashed lines.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(r["N"] for r in rows))
    x = {label: i for i, label in enumerate(labels)}
    methods = list(dict.fromkeys(r["method"] for r in rows))
    # the number of stars under each N; a range when the methods do not have the same stars
    ticks, uneven = [], False
    for label in labels:
        n = [r["n"] for r in rows if r["N"] == label and r["method"] != metrics.RANDOM]
        if n and min(n) != max(n):
            uneven = True
            ticks.append(f"{label}\n{min(n)} to {max(n)} stars")
        else:
            ticks.append(f"{label}\n{n[0] if n else 0} stars")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in zip(axes, ("strict@1", "ratio@1"),
                              ("the period itself", "also half, double and other small ratios")):
        named = 0
        for m in methods:
            pts = [(x[r["N"]], r[key]) for r in rows if r["method"] == m and np.isfinite(r[key])]
            if not pts:
                continue
            xs, ys = zip(*pts)
            if m == metrics.RANDOM:
                ax.plot(xs, ys, color="#8a8a86", lw=1.5, ls=(0, (4, 3)), label="chance (random periods)")
                continue
            style = "-" if named < len(COLOURS) else "--"
            ax.plot(xs, ys, color=COLOURS[named % len(COLOURS)], marker=MARKERS[named % len(MARKERS)],
                    ms=6, lw=2, ls=style, label=m)
            named += 1
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(range(len(labels)), ticks)
        ax.set_xlabel("observations in the window (N)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#dddcd6", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("share of stars")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"Share of stars whose first candidate is right (within {tol:.1%}), against the number of observations",
                 x=0.01, ha="left", fontsize=12)
    if uneven:
        fig.text(0.01, -0.02, "WARNING: the methods do not all have the same stars (see the table of rows per "
                 "method). The lines are not like for like.", ha="left", va="top", fontsize=9, color="#e34948")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def sparse_report(table, args, result: dict) -> None:
    """Print the tables of the sparse test and add them to ``result``."""
    labels = n_labels(table)
    n_empty = sum(1 for x in table["n_obs"] if not x)
    if n_empty:
        print(f"NOTE: {n_empty} rows have no N (whole light curves). They are left out of the tables by N.")
        table = subset(table, [bool(x) for x in table["n_obs"]])
    reference = None
    if args.points:
        from period.points import read_points

        reference = {(r.gaia_id, r.n_obs) for r in read_points(args.points)[0]}
    rc = row_check(table, reference)
    common = rc.pop("common")
    where = "of the points file" if reference is not None else "that any method has"
    if rc["same"]:
        print(f"Like for like: every method has the same {rc['reference_rows']} (star, N) rows ({where}).")
    else:
        print(f"WARNING: NOT LIKE FOR LIKE. The methods do not all have the same (star, N) rows. "
              f"There are {rc['reference_rows']} rows {where}; {rc['common_rows']} of them are in every method.")
        print(metrics.format_table([{"method": r["method"], "rows": r["rows"], "missing": r["missing"],
                                     "twice": r["twice"],
                                     "missing by N": ", ".join(f"{k}: {v}" for k, v in sorted(
                                         r["missing_by_n"].items(), key=lambda kv: n_obs_sort(kv[0]))) or "-"}
                                    for r in rc["methods"]]))
        if args.common:
            keep_rows = [(g, n) in common for g, n in zip(table["gaia_id"], table["n_obs"])]
            table = subset(table, keep_rows)
            labels = n_labels(table)
            print(f"--common: only the {rc['common_rows']} rows that every method has are scored "
                  f"({sum(keep_rows)} of {len(keep_rows)} candidate rows).")
            if not labels:
                print("No row is in every method. Nothing to score.")
                result["like_for_like_rows"] = rc
                return
        else:
            print("Each method is scored on its own rows, so the numbers of two methods can be for other "
                  "stars. Use --common to score only the rows that every method has.")
    rc["common_only"] = bool(args.common and not rc["same"])
    result["like_for_like_rows"] = rc
    print(f"Sparse test: the rows are grouped by N ({', '.join(labels)}). Each N has its own stars "
          f"(a star needs N points in its window) and its own chance row.")
    result["by_n"] = {f"{tol:g}": by_n_rows(table, tol, args.ks) for tol in args.tols}
    tol_key = f"{args.class_tol:g}"
    main_rows = result["by_n"].get(tol_key) or by_n_rows(table, args.class_tol, args.ks)
    print(f"\nFirst candidate against N, tolerance {args.class_tol:.1%}: strict@1 / ratio@1")
    print(metrics.format_table(pivot(main_rows)))
    stars: dict = {}
    for r in main_rows:
        if r["method"] != metrics.RANDOM:
            stars.setdefault(r["method"], {"method": r["method"]})[r["N"]] = r["n"]
    per_n = {label: {row.get(label, 0) for row in stars.values()} for label in labels}
    if all(len(v) == 1 for v in per_n.values()):
        print("stars per N (the same for every method): " + ", ".join(f"{k}: {min(v)}" for k, v in per_n.items()))
    else:
        print("WARNING: stars per N, per method (they differ; a blank cell above means no star):")
        print(metrics.format_table([{label: row.get(label, 0) if label != "method" else row["method"]
                                     for label in ["method"] + labels} for row in stars.values()]))
    keep = ["N", "method", "n", "failed"] + [f"{kind}@{k}" for kind in ("strict", "ratio") for k in args.ks]
    for tol, rows in result["by_n"].items():
        print(f"\nRecall at k by N, tolerance {float(tol):.1%} (share of stars)")
        print(metrics.format_table(rows, keep))
    lo, hi = metrics.period_range(table)
    print("\n" + metrics.CHANCE_NOTE.format(k=max(args.ks), lo=lo, hi=hi))

    if not args.no_classes:
        rows = by_n_class_rows(table, args.class_tol, args.ks, args.class_field, args.top_classes)
        result["by_n_per_class"] = rows
        print(f"\nFirst candidate against N per class ({args.class_field}, the {args.top_classes} classes with "
              f"the most stars), tolerance {args.class_tol:.1%}: strict@1 / ratio@1")
        for c in dict.fromkeys(r["class"] for r in rows):
            sel = [r for r in rows if r["class"] == c]
            n_c = max(r["n"] for r in sel)
            print(f"\n{c} (at most {n_c} stars per N)")
            print(metrics.format_table(pivot(sel)))

    if args.points:
        from period import reference

        prow, _ = read_points(args.points)
        limits = reference.detection_limits(prow, lo, hi, args.fap)
        result["detection_limit"] = {
            "fap": args.fap, "tol": args.class_tol,
            "rows": [{"gaia_id": g, "n_obs": lab, **v} for (g, lab), v in limits.items()],
        }
        per_star = {g: v for (g, _), v in limits.items()}.values()
        ratio = np.array([v["sigma_resid"] / v["sigma_err"] for v in per_star
                          if np.isfinite(v["sigma_resid"]) and v["sigma_err"] > 0])
        if ratio.size:
            result["detection_limit"]["sigma_resid_over_err"] = {
                "stars": int(ratio.size), "median": float(np.median(ratio)), "min": float(ratio.min()),
                "max": float(ratio.max())}
        print(f"\nClassical detection limit, FAP = {args.fap:g}. The amplitude A comes from a sinusoid fit at the "
              "catalogue period (or half of it) to the largest row of the star. Both forms assume a "
              "sinusoid in white noise: a guide, not a hard bound.")
        print("The limit is given for two noise values. (1) sigma = the median reported error of the points: "
              "the main one. (2) sigma = the scatter of the residuals of the sinusoid fit. For a star that is "
              "not a sinusoid the residuals still hold signal, so (2) is larger, the limit is larger, and more "
              "rows count as below it. Quote (1); (2) shows how much the choice matters.")
        if ratio.size:
            print(f"Residual scatter / reported error, {ratio.size} stars: median {np.median(ratio):.2f}, "
                  f"from {ratio.min():.2f} to {ratio.max():.2f}.")
        forms = (("n_min", "N_min = 4 ln(M / FAP) (sigma / A)^2  (many points)"),
                 ("n_min_finite", "N_min = 3 + 2 ln(M / FAP) / ln(1 + A^2 / (2 sigma^2))  (also right for few points)"))
        noises = (("", "sigma = the reported error"), ("_resid", "sigma = the scatter of the fit residuals"))
        for end, noise in noises:
            for form, text in forms:
                key = form + end
                recall, count = limit_rows(table, limits, args.class_tol, args.ks, key)
                result["detection_limit"][key] = {"formula": text, "sigma": noise, "recall": recall, "counts": count}
                print(f"\n{text}, {noise}\nHow many (star, N) rows are below the limit:")
                print(metrics.format_table(count, digits=1))
                print(f"Recall below and above this limit, tolerance {args.class_tol:.1%}")
                print(metrics.format_table(recall, ["rows"] + keep[1:]))
    else:
        print("\n(no --points file given: the detection-limit table is skipped)")

    result["top1_relation"] = []
    lab = np.asarray(table["n_obs"], dtype=object)
    for label in labels:
        for r in relation_rows(subset(table, lab == label), args.class_tol):
            result["top1_relation"].append({"N": label, **r})
    print(f"\nFirst candidate against the true period, tolerance {args.class_tol:.1%} (number of stars)")
    print(metrics.format_table(result["top1_relation"]))

    result["timing"] = timing_rows(table)
    print("\nTiming (seconds per row; the warm-up is not in them)")
    print(metrics.format_table(result["timing"]))
    print("NOTE: the two clocks are not the same. A model row is the forward pass of a batch divided by its rows "
          "(GPU in the job; making the tokens is not in it). A classical row is one row at a time, with peak "
          "picking and refining. Do not compare the two columns as speeds. "
          "Exception: rows with N = whole (experiments.eval.period_whole). There the model's time is end to end per star.")
    result["timing_note"] = "model: batched forward pass per row; classical: one row at a time with peak picking and refining; not comparable"

    fig = args.fig or (str(Path(args.out).with_suffix(".png")) if args.out else None)
    if fig and fig != "none":
        draw_top1(main_rows, fig, args.class_tol)
        result["figure"] = str(fig)
        print(f"\nwrote {fig}")


def n_obs_sort(label):
    from period.points import n_obs_key

    return n_obs_key(label)


def _write(args, result) -> None:
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="candidates files (parquet)")
    ap.add_argument("--tols", type=float, nargs="*", default=list(metrics.TOLERANCES),
                    help="relative tolerances")
    ap.add_argument("--ks", type=int, nargs="*", default=list(metrics.KS))
    ap.add_argument("--class-field", default="superclass_str",
                    choices=("superclass_str", "class_str"))
    ap.add_argument("--class-tol", type=float, default=0.01,
                    help="tolerance of the per-class table and of the relation table")
    ap.add_argument("--no-classes", action="store_true", help="skip the per-class table")
    ap.add_argument("--fold", action="store_true",
                    help="also the fold table (reads the light curves: give --root)")
    ap.add_argument("--fold-bins", type=int, default=10, help="phase bins of the fold table")
    ap.add_argument("--root", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--surveys", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="write all tables to this JSON file")
    g = ap.add_argument_group("the sparse test (rows with an N)")
    g.add_argument("--points", default=None,
                   help="the points file: adds the classical detection limit N_min")
    g.add_argument("--mismatch", default="stop", choices=("stop", "skip", "keep"),
                   help="with --points, a candidates file made from other points: stop (default, exit 2), "
                        "skip the file and go on, or keep it in the tables")
    g.add_argument("--allow-no-id", action="store_true",
                   help="with --points, accept a candidates file that has no points_id in its notes (a NOTE "
                        "is printed; its points cannot be checked)")
    g.add_argument("--common", action="store_true",
                   help="score only the (star, N) rows that every method has")
    g.add_argument("--fap", type=float, default=0.01, help="false-alarm probability of N_min")
    g.add_argument("--top-classes", type=int, default=6, help="classes in the per-class tables by N")
    g.add_argument("--fig", default=None,
                   help="the figure (png): first candidate against N. Default with --out: the same name "
                        "with .png. 'none' = no figure")
    args = ap.parse_args(argv)

    check, code = None, 0
    if args.points:
        check = check_files(args.files, args.points, args.allow_no_id)
        bad = print_check(check)
        if bad and args.mismatch == "stop":
            print("STOP: the files above were not made from this points file (or cannot be shown to be), so the "
                  "comparison would not be like for like. Make them again from this points file, or leave them out (--mismatch skip), "
                  "or score them anyway (--mismatch keep).")
            return 2
        if bad and args.mismatch == "skip":
            names = {f["file"] for f in bad}
            args.files = [f for f in args.files if str(f) not in names]
            print(f"--mismatch skip: {len(names)} file(s) left out: {', '.join(sorted(names))}")
            if not args.files:
                print("STOP: no candidates file is left.")
                return 2
            code = 3  # the tables are made, but not for every file that was given
        elif bad:
            print("--mismatch keep: these files stay in the tables. The comparison is NOT like for like.")
    table = read_candidates(args.files)
    n_stars = len(set(table["gaia_id"]))
    print(f"{len(args.files)} file(s), {len(table['method'])} rows, {n_stars} stars, "
          f"{len(_methods(table))} methods")
    result: dict = {"files": [str(f) for f in args.files]}
    if check is not None:
        result["like_for_like"] = dict(check, mismatch=args.mismatch)

    if n_labels(table):
        sparse_report(table, args, result)
        _write(args, result)
        return code

    result["recall"] = recall_blocks(table, args.tols, args.ks)
    for tol, rows in result["recall"].items():
        print(f"\nRecall at k, tolerance {float(tol):.1%} (share of stars)")
        print(metrics.format_table(rows))
    lo, hi = metrics.period_range(table)
    print("\n" + metrics.CHANCE_NOTE.format(k=max(args.ks), lo=lo, hi=hi))

    if not args.no_classes:
        result["recall_per_class"] = class_rows(table, args.class_tol, args.ks, args.class_field)
        print(f"\nRecall at k per class ({args.class_field}), tolerance {args.class_tol:.1%}")
        print(metrics.format_table(result["recall_per_class"]))

    result["top1_relation"] = relation_rows(table, args.class_tol)
    print(f"\nFirst candidate against the true period, tolerance {args.class_tol:.1%} (number of stars)")
    print(metrics.format_table(result["top1_relation"]))

    result["timing"] = timing_rows(table)
    print("\nTiming (seconds per star; the warm-up is not in them)")
    print(metrics.format_table(result["timing"]))

    limit = grid_limit(table, args.tols)
    if limit:
        result["grid_limit"] = limit
        print(f"\nGrid limit ({limit['stars']} stars, median step {limit['median_step_cpd']:.3g} c/d). "
              "The grid is even in frequency, so half a grid step is a relative period error of "
              "P x step / 2. period_above_d: above this period half a step is more than the "
              "tolerance. stars_above: stars with such a catalogue period.")
        print(metrics.format_table(limit["rows"]))
        if limit["refined"] == "yes":
            print("The candidates were refined (a parabola through each peak), so they are not "
                  "tied to the grid: the error is usually a small part of a step (about 1/20 for "
                  "Lomb-Scargle and PDM, less gain for the other methods). For the stars counted "
                  "above, a strict miss at that tolerance can still be the grid.")
        else:
            print(f"Refined candidates: {limit['refined']}. Candidates that are NOT refined sit on "
                  "grid points: for these stars a strict miss can be the grid, not the method.")

    if args.fold:
        meta = table["file_meta"][0] if table["file_meta"] else {}
        root = args.root or meta.get("root")
        split = args.split or meta.get("split") or "test"
        surveys = args.surveys or meta.get("surveys")
        if not root:
            ap.error("--fold needs --root (the file has no note of it)")
        result["fold"] = fold_rows(table, root, split, surveys, args.fold_bins)
        print("\nFold tightness: median PDM theta (lower is tighter) at the first candidate, at "
              "twice and half of it, and at the catalogue period; as_tight = share of stars "
              "whose fold at the candidate is as tight as at the catalogue period (within 5 %)")
        print(metrics.format_table(result["fold"]))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
