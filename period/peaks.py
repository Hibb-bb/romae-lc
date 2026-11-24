"""The shared peak picker (numpy only).

A periodogram on an oversampled grid has several samples on every peak. The
top-k samples would then be k samples of the same peak. This picker returns
k different peaks: local maxima, taken from the highest down, where each new
peak must be far enough from every peak already taken.

"Far enough" for two frequencies f1 and f2 means
    |f1 - f2| >= max(min_rel * max(f1, f2), min_rayleigh / baseline).
The first term is a relative distance (default 0.1 %). The second term is a
floor of a few Rayleigh widths; it matters at low frequency, where 0.1 % of
the frequency is less than the width of one peak.

Used for nifty-ls, which has no peak picker. cuPeriod has its own
(``Periodogram.best_periods``: local maxima at least 3 Rayleigh widths apart).

Both pickers return grid points. :func:`refine_peaks` then moves each peak
to the top of the parabola through the peak sample and its two neighbours.
Without this step the error of a candidate is up to half a grid step, and
on a grid that is even in frequency half a step is a relative period error
of ``P * df / 2``: more than 0.1 % for long periods.
"""

from __future__ import annotations

import numpy as np

MIN_REL = 1e-3
MIN_RAYLEIGH = 3.0


def local_maxima(score: np.ndarray) -> np.ndarray:
    """Indices of the local maxima of ``score``; the two ends count too.

    A non-finite value is never a maximum. A flat top gives its left edge.
    An end counts when it is higher than its one neighbour.
    """
    s = np.where(np.isfinite(score), score, -np.inf)
    n = s.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64) if np.isfinite(s[0]) else np.empty(0, dtype=np.int64)
    inner = np.flatnonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])) + 1
    ends = []
    if s[0] > s[1]:
        ends.append(0)
    if s[-1] > s[-2]:
        ends.append(n - 1)
    return np.concatenate([inner, np.asarray(ends, dtype=np.int64)]).astype(np.int64)


def pick_peaks(
    frequency: np.ndarray,
    score: np.ndarray,
    k: int,
    baseline: float | None = None,
    min_rel: float = MIN_REL,
    min_rayleigh: float = MIN_RAYLEIGH,
    maximize: bool = True,
) -> np.ndarray:
    """Indices of the ``k`` best distinct peaks, best first.

    Args:
        frequency: The trial frequencies (any order).
        score: The periodogram value at each frequency.
        k: The number of peaks wanted. Fewer come back when there are fewer.
        baseline: The time baseline in days, for the Rayleigh floor. None
            means no floor.
        min_rel: The smallest relative distance between two peaks.
        min_rayleigh: The floor in Rayleigh widths ``1 / baseline``.
        maximize: False when a low score is good (PDM, entropy, string length).
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if frequency.shape != score.shape or frequency.ndim != 1:
        raise ValueError("frequency and score must be 1-D arrays of the same length")
    if k <= 0 or score.size == 0:
        return np.empty(0, dtype=np.int64)
    s = score if maximize else -score
    cand = local_maxima(s)
    if cand.size == 0:
        return np.empty(0, dtype=np.int64)
    cand = cand[np.argsort(s[cand], kind="stable")[::-1]]
    floor = min_rayleigh / baseline if baseline and baseline > 0 else 0.0
    chosen: list[int] = []
    f_chosen: list[float] = []
    for idx in cand:
        f = float(frequency[idx])
        if all(abs(f - g) >= max(min_rel * max(f, g), floor) for g in f_chosen):
            chosen.append(int(idx))
            f_chosen.append(f)
            if len(chosen) >= k:
                break
    return np.asarray(chosen, dtype=np.int64)


def refine_peaks(frequency: np.ndarray, score: np.ndarray, idx) -> np.ndarray:
    """The frequencies of the peaks at ``idx``, moved off the grid.

    For each peak: a parabola through the sample and its two neighbours, and
    the frequency where the parabola has its top (or its bottom, for a score
    where low is good; both work). The result is never more than about half
    a grid step away from the sample.

    The grid frequency is kept when the peak is at an end of the grid, when a
    value is not finite, or when the sample is not the highest (lowest) of
    the three.

    Args:
        frequency: The trial frequencies, sorted (any spacing).
        score: The periodogram value at each frequency.
        idx: The indices of the peaks (from a peak picker).
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64).ravel()
    out = frequency[idx].copy()
    inner = np.flatnonzero((idx > 0) & (idx < frequency.size - 1))
    if inner.size == 0:
        return out
    i = idx[inner]
    x1, y0, y1, y2 = frequency[i], score[i - 1], score[i], score[i + 1]
    a = x1 - frequency[i - 1]  # step to the left neighbour  (> 0 on a rising grid)
    b = x1 - frequency[i + 1]  # step to the right neighbour (< 0 on a rising grid)
    d0, d2 = y1 - y0, y1 - y2
    with np.errstate(all="ignore"):
        shift = -0.5 * (a * a * d2 - b * b * d0) / (a * d2 - b * d0)
    top = ((d0 >= 0) & (d2 >= 0)) | ((d0 <= 0) & (d2 <= 0))  # the sample is the extreme one
    lo, hi = np.minimum(-a, -b), np.maximum(-a, -b)
    ok = top & np.isfinite(shift) & (shift > lo) & (shift < hi)
    out[inner[ok]] = x1[ok] + shift[ok]
    return out
