"""Scoring of candidate periods (numpy only; no period-finding tool is imported).

The same code scores the classical baselines and, later, the candidates of
our own model. Everything works on plain arrays; the helper at the end reads
a candidates file (see ``period/README.md``).

Parts:
    match, match_alias       is one period right, and by which relation
    recall_at_k              is the true period among the first k candidates
    chance_recall            the same for random candidates (the chance level)
    pdm_theta, phase_dispersion, fold_report
                             how tight the folded light curve is
    score_file               read a candidates file and print one table
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Relative tolerances: 10 %, 1 %, 0.1 %.
TOLERANCES = (0.1, 0.01, 0.001)
#: The k values of recall at k.
KS = (1, 3, 5, 10)
#: Period ratios p_pred / p_true that count as "the same period up to a small
#: integer ratio", as (numerator, denominator).
RATIOS = ((1, 2), (2, 1), (1, 3), (3, 1), (3, 2), (2, 3))
#: One-day sampling aliases: f_pred = |f_true +- k * f_day|.
DAY_K = (1, 2)
#: The day frequencies in cycles per day: the solar day and the sidereal day.
DAY_FREQS = (1.0, 1.0027379)
#: The period range of the random candidates of the chance level, in days.
P_MIN, P_MAX = 0.02, 500.0
#: The name of the chance row in the tables.
RANDOM = "(random)"


def rel_err(p_pred, p_true):
    """``|p_pred - p_true| / p_true``; inf where a value is missing or not positive."""
    p_pred = np.asarray(p_pred, dtype=np.float64)
    p_true = np.asarray(p_true, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.abs(p_pred - p_true) / p_true
    ok = np.isfinite(p_pred) & np.isfinite(p_true) & (p_pred > 0) & (p_true > 0)
    return np.where(ok, err, np.inf)


def match(p_pred, p_true, tol: float = 0.01):
    """True where the relative error of ``p_pred`` is at most ``tol``. Broadcasts."""
    return rel_err(p_pred, p_true) <= tol


def ratio_name(num: int, den: int) -> str:
    """The name of the relation ``p_pred = p_true * num / den``: "2P", "P/2", "3P/2"."""
    if num == den:
        return "P"
    head = "P" if num == 1 else f"{num}P"
    return head if den == 1 else f"{head}/{den}"


def ratio_match(p_pred, p_true, tol: float = 0.01, ratios: Sequence = RATIOS):
    """Which period relation holds, as an integer code. Broadcasts.

    0: none. 1: ``p_pred = p_true``. ``2 + i``: ``p_pred = p_true * ratios[i]``.
    The exact match wins; then the first ratio of the list that fits.
    """
    p_pred = np.asarray(p_pred, dtype=np.float64)
    p_true = np.asarray(p_true, dtype=np.float64)
    code = np.zeros(np.broadcast(p_pred, p_true).shape, dtype=np.int64)
    for i in range(len(ratios) - 1, -1, -1):
        num, den = ratios[i]
        code = np.where(match(p_pred, p_true * (num / den), tol), 2 + i, code)
    return np.where(match(p_pred, p_true, tol), 1, code)


def day_alias_match(
    p_pred, p_true, tol: float = 0.01, day_k: Sequence[int] = DAY_K,
    day_freqs: Sequence[float] = DAY_FREQS,
):
    """The one-day alias that fits, as a signed integer. Broadcasts.

    ``+k``: ``f_pred = f_true + k`` cycles per day. ``-k``: ``f_pred = |f_true - k|``.
    0: none. The smallest k wins. Both the solar and the sidereal day are tried.
    """
    p_pred = np.asarray(p_pred, dtype=np.float64)
    p_true = np.asarray(p_true, dtype=np.float64)
    out = np.zeros(np.broadcast(p_pred, p_true).shape, dtype=np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_true = 1.0 / p_true
        for k in sorted(day_k, reverse=True):
            for day in day_freqs:
                for sign in (-1, 1):
                    f_alias = np.abs(f_true + sign * k * day)
                    hit = match(p_pred, 1.0 / f_alias, tol)
                    out = np.where(hit, sign * k, out)
    return out


@dataclass(frozen=True)
class AliasMatch:
    """How one predicted period relates to the true period."""

    exact: bool  # within tol of the true period
    relation: str | None  # "P", "2P", "P/2", "3P", "P/3", "3P/2", "2P/3", or None
    day_alias: str | None  # "f+1", "|f-1|", "f+2", "|f-2|", or None

    @property
    def ratio(self) -> bool:
        """Right up to a small integer ratio (the exact match counts too)."""
        return self.relation is not None

    @property
    def any(self) -> bool:
        """Right up to a ratio or a one-day alias."""
        return self.relation is not None or self.day_alias is not None


def day_name(code: int) -> str | None:
    if code == 0:
        return None
    return f"f+{code}" if code > 0 else f"|f-{-code}|"


def match_alias(
    p_pred: float, p_true: float, tol: float = 0.01, ratios: Sequence = RATIOS,
    day_k: Sequence[int] = DAY_K, day_freqs: Sequence[float] = DAY_FREQS,
) -> AliasMatch:
    """Is ``p_pred`` right, and by which relation (one pair of numbers).

    ``relation`` names the period ratio that fits: "P" for the period itself,
    "2P" for twice the period, "P/2" for half of it, and so on for the pairs
    in ``ratios``. ``day_alias`` is a separate flag for the one-day sampling
    aliases ``f_pred = |f_true +- k|`` cycles per day.
    """
    code = int(ratio_match(p_pred, p_true, tol, ratios))
    relation = None if code == 0 else "P" if code == 1 else ratio_name(*ratios[code - 2])
    day = int(day_alias_match(p_pred, p_true, tol, day_k, day_freqs))
    return AliasMatch(exact=code == 1, relation=relation, day_alias=day_name(day))


def pad_candidates(lists: Sequence, k: int | None = None) -> np.ndarray:
    """Lists of candidate periods as one array [stars, k], padded with NaN."""
    k = max([len(x) for x in lists] + [1]) if k is None else k
    out = np.full((len(lists), k), np.nan)
    for i, x in enumerate(lists):
        x = np.asarray(x, dtype=np.float64)[:k]
        out[i, : x.size] = x
    return out


def hits(cands: np.ndarray, p_true: np.ndarray, tol: float, ratios: Sequence = RATIOS) -> dict:
    """Per candidate: is it right. Three boolean arrays [stars, k].

    ``strict``: within ``tol`` of the true period.
    ``ratio``: strict, or right up to one of ``ratios``.
    ``day``: ratio, or a one-day alias of the true period.
    """
    truth = np.asarray(p_true, dtype=np.float64)[:, None]
    code = ratio_match(cands, truth, tol, ratios)
    day = day_alias_match(cands, truth, tol)
    return {"strict": code == 1, "ratio": code > 0, "day": (code > 0) | (day != 0)}


def recall_at_k(
    cands,
    p_true,
    classes: Sequence[str] | None = None,
    ks: Sequence[int] = KS,
    tols: Sequence[float] = TOLERANCES,
    ratios: Sequence = RATIOS,
) -> list[dict]:
    """Is the true period among the first k candidates.

    Args:
        cands: Candidate periods [stars, K], best first, NaN where a star has
            fewer candidates (a star whose method failed has none and counts
            as a miss). A list of lists works too.
        p_true: The true period of each star. A star without a positive true
            period is left out.
        classes: The class name of each star, for the rows per class.
        ks, tols, ratios: The k values, the tolerances, the alias ratios.

    Returns:
        One dict per (group, tolerance): ``group`` ("all" or a class name),
        ``n`` (the number of stars), ``tol``, and for each k the share of
        stars with a hit among the first k: ``strict@k``, ``ratio@k`` (also
        right up to a small integer ratio) and ``day@k`` (also right as a
        one-day alias).

    Read ``ratio@k`` and ``day@k`` next to :func:`chance_recall`. With six
    ratios and eight one-day aliases, each with its own tolerance band, a
    large part of the period range counts as a hit at the loose tolerances:
    ten random guesses reach ``ratio@10`` of about 0.8 at 10 %.
    """
    if not isinstance(cands, np.ndarray):
        cands = pad_candidates(cands)
    cands = np.asarray(cands, dtype=np.float64)
    p_true = np.asarray(p_true, dtype=np.float64)
    keep = np.isfinite(p_true) & (p_true > 0)
    cands, p_true = cands[keep], p_true[keep]
    groups = [("all", np.ones(p_true.size, dtype=bool))]
    if classes is not None:
        classes = np.asarray(classes, dtype=object)[keep]
        groups += [(c, classes == c) for c in sorted(set(classes.tolist()))]
    rows = []
    for tol in tols:
        h = hits(cands, p_true, tol, ratios)
        for name, mask in groups:
            row = {"group": name, "n": int(mask.sum()), "tol": float(tol)}
            for kind, arr in h.items():
                for k in ks:
                    found = arr[mask, :k].any(axis=1)
                    row[f"{kind}@{k}"] = float(found.mean()) if found.size else float("nan")
            rows.append(row)
    return rows


def chance_recall(
    p_true,
    classes: Sequence[str] | None = None,
    ks: Sequence[int] = KS,
    tols: Sequence[float] = TOLERANCES,
    ratios: Sequence = RATIOS,
    p_min: float = P_MIN,
    p_max: float = P_MAX,
    n_draws: int = 20,
    seed: int = 0,
) -> list[dict]:
    """The chance level of :func:`recall_at_k`: the recall of random candidates.

    Each star gets ``max(ks)`` random candidate periods, drawn evenly in
    log period between ``p_min`` and ``p_max`` (the range the methods
    searched). They are scored against the same true periods with the same
    rules. This is done ``n_draws`` times and the shares are averaged. The
    rows have the same keys as the rows of :func:`recall_at_k`.

    A method is only as good as its distance from these numbers. The strict
    recall of random candidates is small. The alias-tolerant recall is not:
    see the note in :func:`recall_at_k`.
    """
    if not 0 < p_min < p_max:
        raise ValueError(f"need 0 < p_min < p_max, got {p_min}, {p_max}")
    p_true = np.asarray(p_true, dtype=np.float64)
    rng = np.random.default_rng(seed)
    total: list[dict] | None = None
    for _ in range(max(int(n_draws), 1)):
        cands = np.exp(rng.uniform(np.log(p_min), np.log(p_max), size=(p_true.size, max(ks))))
        rows = recall_at_k(cands, p_true, classes, ks=ks, tols=tols, ratios=ratios)
        if total is None:
            total = rows
        else:
            for acc, row in zip(total, rows):
                for key in row:
                    if "@" in key:
                        acc[key] += row[key]
    for acc in total:
        for key in acc:
            if "@" in key:
                acc[key] /= max(int(n_draws), 1)
    return total


def unique_stars(table: dict) -> np.ndarray:
    """The index of the first row of each star of a candidates table."""
    ids = table.get("gaia_id")
    if ids is None:
        return np.arange(len(table["period_true"]))
    seen, keep = set(), []
    for i, gid in enumerate(ids):
        if gid not in seen:
            seen.add(gid)
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def period_range(table: dict) -> tuple[float, float]:
    """The period range the files were searched in (from their notes), else the default."""
    for meta in table.get("file_meta") or []:
        if meta.get("p_min") and meta.get("p_max"):
            return float(meta["p_min"]), float(meta["p_max"])
    return P_MIN, P_MAX


def top1_relations(cands, p_true, tol: float = 0.01, ratios: Sequence = RATIOS) -> dict:
    """How the first candidate relates to the true period: a count per relation.

    Keys: "P", the names of ``ratios`` ("2P", "P/2", ...), "day" (a one-day
    alias that is not a ratio), "none", and "missing" (no candidate).
    """
    if not isinstance(cands, np.ndarray):
        cands = pad_candidates(cands)
    p_true = np.asarray(p_true, dtype=np.float64)
    keep = np.isfinite(p_true) & (p_true > 0)
    first, p_true = cands[keep, 0], p_true[keep]
    code = ratio_match(first, p_true, tol, ratios)
    day = day_alias_match(first, p_true, tol)
    out = {"P": int((code == 1).sum())}
    for i, (num, den) in enumerate(ratios):
        out[ratio_name(num, den)] = int((code == 2 + i).sum())
    missing = ~np.isfinite(first)
    out["day"] = int(((code == 0) & (day != 0)).sum())
    out["none"] = int(((code == 0) & (day == 0) & ~missing).sum())
    out["missing"] = int(missing.sum())
    return out


# --- phase dispersion ---------------------------------------------------------


def _theta_sums(t, y, period: float, n_bins: int) -> tuple[float, int, float, int]:
    """The four sums behind theta for one band.

    Returns (sum of squares inside the bins, its degrees of freedom,
    sum of squares around the mean, its degrees of freedom).
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if y.size < 2 or not (np.isfinite(period) and period > 0):
        return 0.0, 0, 0.0, 0
    phase = np.mod((t - t.min()) / period, 1.0)
    idx = np.minimum((phase * n_bins).astype(np.int64), n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    s1 = np.bincount(idx, weights=y, minlength=n_bins)
    s2 = np.bincount(idx, weights=y * y, minlength=n_bins)
    used = count >= 2  # an empty bin or a bin with one point has no variance
    ss_bins = float(np.sum(s2[used] - s1[used] ** 2 / count[used]))
    dof_bins = int(np.sum(count[used] - 1))
    ss_total = float(np.sum((y - y.mean()) ** 2))
    return max(ss_bins, 0.0), dof_bins, ss_total, int(y.size - 1)


def _theta(sums) -> float:
    ss_bins, dof_bins, ss_total, dof_total = sums
    if dof_bins <= 0 or dof_total <= 0 or ss_total <= 0:
        return float("nan")
    return (ss_bins / dof_bins) / (ss_total / dof_total)


def pdm_theta(t, y, period: float, n_bins: int = 10) -> float:
    """The PDM statistic theta of one band folded at ``period`` (Stellingwerf 1978).

    The points are folded and put into ``n_bins`` phase bins of equal width.
    theta is the pooled variance inside the bins over the variance of all
    points:

        s^2     = sum_j (n_j - 1) s_j^2 / (sum_j n_j - M)
        theta   = s^2 / sigma^2

    where the sums run over the M bins with at least two points. A bin that
    is empty or holds one point is left out: it has no variance, and it is
    not counted in M. theta is near 1 at a wrong period and well below 1 at
    the right one; lower means a tighter fold. No errors are used (as in the
    paper). NaN when it cannot be computed (fewer than two points, no bin
    with two points, or a constant band).
    """
    return _theta(_theta_sums(t, y, period, n_bins))


def phase_dispersion(bands: dict, period: float, n_bins: int = 10) -> dict:
    """theta of every band and of all bands together.

    Args:
        bands: ``{band: (t, y)}`` or ``{band: (t, y, err)}``.
        period: The fold period in days.

    Returns:
        ``{"bands": {band: theta}, "combined": theta}``. The combined value
        pools the sums of the bands: each band is binned by itself and
        compared with its own mean, so a brightness offset between bands
        does not count as scatter.
    """
    per_band, total = {}, np.zeros(4)
    for name, values in bands.items():
        sums = _theta_sums(values[0], values[1], period, n_bins)
        per_band[name] = _theta(sums)
        if sums[1] > 0 and sums[3] > 0:
            total += np.asarray(sums, dtype=np.float64)
    return {"bands": per_band, "combined": _theta(tuple(total))}


def fold_report(bands: dict, p_pred: float, p_true: float | None = None, n_bins: int = 10) -> dict:
    """Combined theta at the predicted period, at twice and at half of it.

    A fold at 2P is tight too (the curve is drawn twice), and for an
    eclipsing star with two equal dips the fold at P/2 can be tight. So the
    three values are given side by side, and the same three for the
    catalogue period when it is given.

    Keys: ``pred``, ``pred_x2``, ``pred_half`` and, with ``p_true``,
    ``true``, ``true_x2``, ``true_half``.
    """
    out = {}
    for tag, p in (("pred", p_pred), ("true", p_true)):
        if p is None:
            continue
        for suffix, factor in (("", 1.0), ("_x2", 2.0), ("_half", 0.5)):
            ok = p is not None and np.isfinite(p) and p > 0
            out[tag + suffix] = (
                phase_dispersion(bands, p * factor, n_bins)["combined"] if ok else float("nan")
            )
    return out


# --- tables -------------------------------------------------------------------


def format_table(rows: list[dict], columns: Sequence[str] | None = None, digits: int = 3) -> str:
    """Rows of dicts as a plain text table."""
    if not rows:
        return "(no rows)"
    columns = list(columns or rows[0].keys())

    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "-" if not np.isfinite(v) else f"{v:.{digits}f}"
        return str(v)

    text = [[cell(r.get(c, "")) for c in columns] for r in rows]
    width = [max(len(c), *(len(t[i]) for t in text)) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, width))]
    lines.append("  ".join("-" * w for w in width))
    for t, r in zip(text, rows):
        lines.append(
            "  ".join(
                s.ljust(w) if isinstance(r.get(c, ""), str) else s.rjust(w)
                for s, w, c in zip(t, width, columns)
            )
        )
    return "\n".join(lines)


def recall_table(
    table: dict, tol: float = 0.01, ks: Sequence[int] = KS, chance: bool = True,
    p_min: float | None = None, p_max: float | None = None,
) -> list[dict]:
    """One row per method: recall at k (strict, ratio, day) over all stars.

    ``table`` is what :func:`period.io.read_candidates` returns: a dict of
    columns with one entry per (star, method).

    With ``chance`` the last row, named "(random)", is the chance level:
    random candidates for the same stars (see :func:`chance_recall`), drawn
    in ``[p_min, p_max]``. The range is taken from the notes of the files
    when it is not given.
    """
    methods = np.asarray(table["method"], dtype=object)
    p_true = np.asarray(table["period_true"], dtype=np.float64)
    cands = pad_candidates(table["periods"], max(ks))
    failed = np.array([bool(e) for e in table.get("error", [""] * methods.size)])
    rows = []
    for m in dict.fromkeys(methods.tolist()):
        sel = methods == m
        r = recall_at_k(cands[sel], p_true[sel], ks=ks, tols=(tol,))[0]
        row = {"method": m, "n": r["n"], "failed": int(failed[sel].sum())}
        row.update({key: r[key] for key in r if "@" in key})
        rows.append(row)
    if chance and rows:
        lo, hi = period_range(table)
        lo, hi = p_min or lo, p_max or hi
        r = chance_recall(p_true[unique_stars(table)], ks=ks, tols=(tol,), p_min=lo, p_max=hi)[0]
        row = {"method": RANDOM, "n": r["n"], "failed": 0}
        row.update({key: r[key] for key in r if "@" in key})
        rows.append(row)
    return rows


CHANCE_NOTE = (
    "The row (random) is the chance level: {k} random periods per star, even in log period "
    "from {lo:g} to {hi:g} d, scored against the same true periods. Read every number against "
    "it. ratio@k and day@k accept many periods (6 ratios, 8 one-day aliases), so at a loose "
    "tolerance random guesses score high there."
)


def score_file(paths, tol: float = 0.01, ks: Sequence[int] = KS, show: bool = True) -> list[dict]:
    """Read one or more candidates files and print one recall table.

    The table has one row per method. ``strict@k``: the true period is among
    the first k candidates within ``tol``. ``ratio@k``: also right when a
    candidate is the true period times a small integer ratio. ``day@k``:
    also right when a candidate is a one-day alias. The last row, "(random)",
    is the chance level (see :func:`chance_recall`). ``python -m period.score``
    prints more (per class, per tolerance, timing).
    """
    from period.io import read_candidates

    table = read_candidates(paths)
    rows = recall_table(table, tol=tol, ks=ks)
    if show:
        lo, hi = period_range(table)
        print(f"recall at k, tolerance {tol:g} (share of stars)")
        print(format_table(rows))
        print(CHANCE_NOTE.format(k=max(ks), lo=lo, hi=hi))
    return rows
