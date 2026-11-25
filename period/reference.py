"""Reference methods and the classical detection limit (numpy; one method can use finufft).

Four things that help to read the scores of the sparse test:

``ls_double``
    Lomb-Scargle puts HALF the period first for an eclipsing binary, because
    its two dips look alike. Astronomers fix this with a fold test. This is
    that test: take the first Lomb-Scargle candidate P0, fold the points at
    2 x P0 and compare the two halves of the double cycle. If they differ by
    more than their errors, the answer is 2 x P0. See :func:`halves_differ`.

``ls_offset`` (numpy, and finufft for speed when it is there)
    Lomb-Scargle for several bands: one sinusoid for all bands and one free
    offset per band, fitted together at every trial frequency (the shared
    model of VanderPlas & Ivezic 2015 in its simplest form). A band may have
    any number of points. See :func:`offset_ls_power`.

``prior`` and ``prior_class``
    No light curve at all. The candidates are the most common periods of the
    TRAIN split, the same for every star (``prior``) or for every star of a
    class (``prior_class``, which uses the class label). They show how much
    of a score is knowledge of the population. See :class:`Prior`.

The detection limit
    ``N_min = 4 ln(M / FAP) (sigma / A)^2``: the number of points a sinusoid
    of amplitude A needs, in white noise of size sigma, so that its
    Lomb-Scargle peak stands above the highest noise peak among M
    independent frequencies. See :func:`n_min` for where it comes from and
    what it assumes. It is a guide, not a hard bound. :func:`n_min_finite`
    is the same limit without the large-N shortcut; it matters below about
    30 points.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- ls_double ----------------------------------------------------------------

#: The two halves differ when the largest difference is above this many sigma.
DOUBLE_THRESHOLD = 3.5
#: The points must cover at least this many double cycles (2 x P0).
DOUBLE_MIN_CYCLES = 2.0


def halves_differ(t, y, e, p0: float, n_bins: int | None = None, min_per_cell: int = 2) -> dict:
    """Compare the two halves of the fold at ``2 * p0``.

    The rule. Fold at ``2 * p0``. The first half of the double cycle is "odd",
    the second "even". Cut the phase inside ``p0`` into ``n_bins`` bins. In
    each bin take the weighted mean of the odd points and of the even points.
    If ``p0`` is the true period, the two means agree in every bin. If the
    true period is ``2 * p0`` (two dips of different depth), they differ in
    the bins of the dips. The statistic is the largest difference over the
    bins, in units of its error:

        stat = max over bins of |mean_odd - mean_even| / sqrt(c (1/W_odd + 1/W_even))

    with ``W`` the sum of ``1 / err^2`` of the points. ``c`` rescales the
    errors when they are too small: it is the reduced chi-square of the
    points around the means of their own cells (odd and even apart), and at
    least 1. So scatter that both halves share does not count as a difference.

    Args:
        t, y, e: Times (days), values, errors of one series.
        p0: The candidate period.
        n_bins: Phase bins inside ``p0``. Default: one per 8 points, at least
            2, at most 10.
        min_per_cell: A bin is used when both halves have this many points.

    Returns:
        ``stat`` (NaN when no bin can be used), ``n_bins``, ``bins_used``, ``c``.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    if n_bins is None:
        n_bins = int(min(10, max(2, t.size // 8)))
    out = {"stat": float("nan"), "n_bins": int(n_bins), "bins_used": 0, "c": 1.0}
    if t.size < 2 * min_per_cell or not (np.isfinite(p0) and p0 > 0):
        return out
    cycle = (t - t.min()) / p0
    half = (np.floor(cycle).astype(np.int64) % 2).astype(np.int64)  # 0 = odd half, 1 = even half
    b = np.minimum((np.mod(cycle, 1.0) * n_bins).astype(np.int64), n_bins - 1)
    cell = 2 * b + half
    w = 1.0 / np.square(e)
    count = np.bincount(cell, minlength=2 * n_bins).reshape(n_bins, 2)
    sw = np.bincount(cell, weights=w, minlength=2 * n_bins).reshape(n_bins, 2)
    swy = np.bincount(cell, weights=w * y, minlength=2 * n_bins).reshape(n_bins, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = swy / sw
    resid = y - mean.reshape(-1)[cell]
    dof = t.size - int((count > 0).sum())
    c = max(1.0, float(np.sum(w * resid * resid)) / dof) if dof > 0 else 1.0
    use = (count >= min_per_cell).all(axis=1)
    out.update(bins_used=int(use.sum()), c=c)
    if use.any():
        diff = np.abs(mean[use, 0] - mean[use, 1])
        err = np.sqrt(c * (1.0 / sw[use, 0] + 1.0 / sw[use, 1]))
        out["stat"] = float(np.max(diff / err))
    return out


def ls_double(periods, scores, t, y, e, threshold: float = DOUBLE_THRESHOLD, p_max: float = math.inf,
              min_cycles: float = DOUBLE_MIN_CYCLES, n_bins: int | None = None):
    """The Lomb-Scargle candidates with the fold test on the first one.

    When the two halves of the fold at twice the first candidate differ
    (:func:`halves_differ`, ``stat > threshold``), twice the first candidate
    goes to the front and the other candidates follow in their order. The
    last one drops out, so the list keeps its length. The new first
    candidate gets the score of the old first one.

    The test is not done (the list stays as it is) when ``2 * P0`` is above
    ``p_max``, or when the points cover fewer than ``min_cycles`` double
    cycles: then the two halves are single stretches of time, and any slow
    change would look like a difference.

    Returns ``(periods, scores, info)``; ``info`` has ``doubled`` and the
    numbers of the test.
    """
    periods = np.asarray(periods, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    info = {"doubled": False, "stat": float("nan")}
    if periods.size == 0:
        return periods, scores, info
    p0 = float(periods[0])
    t = np.asarray(t, dtype=np.float64)
    span = float(t.max() - t.min()) if t.size else 0.0
    if not (np.isfinite(p0) and 2.0 * p0 <= p_max and span >= min_cycles * 2.0 * p0):
        return periods, scores, info
    info.update(halves_differ(t, y, e, p0, n_bins))
    if info["stat"] > threshold:
        info["doubled"] = True
        periods = np.concatenate([[2.0 * p0], periods])[: periods.size]
        scores = np.concatenate([[scores[0]], scores])[: scores.size]
    return periods, scores, info


# --- ls_offset ----------------------------------------------------------------

#: The fit has 2 + (number of bands) free numbers. It needs this many points more.
OFFSET_SPARE = 1


def _trig_sums(t: np.ndarray, weights: np.ndarray, grid, mult: int = 1, eps: float = 1e-10) -> np.ndarray:
    """``Sum_j weights[i, j] exp(2 pi i mult f_k t_j)`` for every frequency ``f_k`` of an even grid.

    One fast transform (finufft, type 1) in place of a table of cos and sin of size
    frequencies x points. ``weights``: ``[rows, points]``. Returns ``[rows, grid.n]``, complex.
    """
    import finufft

    half = grid.n // 2
    x = np.mod(2.0 * np.pi * mult * grid.df * t + np.pi, 2.0 * np.pi) - np.pi
    shift = np.exp(2j * np.pi * mult * (grid.f_min + half * grid.df) * t)
    c = np.ascontiguousarray(weights * shift[None, :], dtype=np.complex128)
    # one thread: the problem is small, and more threads only cost time
    out = finufft.nufft1d1(x, c, grid.n, isign=1, eps=eps, nthreads=1)  # modes -half ... n - half - 1
    return np.atleast_2d(out)


def offset_ls_power(bands: dict, frequency, chunk: int = 1 << 21, fast: bool = True) -> np.ndarray:
    """Lomb-Scargle power with one free offset per band, at every trial frequency.

    The model at one trial frequency f is ``offset[band] + a cos(2 pi f t) + b sin(2 pi f t)``:
    one sinusoid for all bands, one offset for each band, all fitted together by weighted least
    squares (weights ``1 / err^2``). The power is the share of the chi2 around the band means
    that the sinusoid takes away, between 0 and 1.

    Why not take each band's mean off first (``period.points.merge_bands``)? With a few points in
    a band that mean is noisy and it holds part of the signal: the points do not cover the cycle
    evenly, so their mean is not the mean of the star. Taking it off removes signal. Here the
    offsets are free numbers of the fit at every frequency, so no signal is lost. With many points
    per band the two give the same answer.

    It assumes the same amplitude and phase in every band (as ``merge_bands`` does). A band with
    one point only fixes its own offset and adds nothing. There is no smallest number of points
    per band; the row as a whole needs 3 points more than it has bands.

    Args:
        bands: ``{band: (mjd, mag, err)}``.
        frequency: A :class:`period.grid.FreqGrid`, or an array of frequencies in cycles per day.
        chunk: Array input: about how many (frequency, point) pairs are worked on at one time.
        fast: With a FreqGrid, use the fast transform of finufft (the library under nifty-ls).
            False, or an array, or no finufft: plain numpy, the same numbers, about 100 times
            slower.
    """
    use = [v for v in bands.values() if v[0].size]
    if not use:
        raise ValueError("no points")
    t = np.concatenate([v[0] for v in use]).astype(np.float64)
    y = np.concatenate([v[1] for v in use]).astype(np.float64)
    w = 1.0 / np.square(np.concatenate([v[2] for v in use]).astype(np.float64))
    if t.size < len(use) + 2 + OFFSET_SPARE:
        raise ValueError(f"{t.size} points in {len(use)} band(s): the fit needs at least {len(use) + 2 + OFFSET_SPARE}")
    member = np.zeros((t.size, len(use)))  # [point, band]: 1 where the point is of the band
    start = 0
    for j, v in enumerate(use):
        member[start : start + v[0].size, j] = 1.0
        start += v[0].size
    w_band = w @ member
    y = y - member @ ((w * y) @ member / w_band)  # the weighted band means off: Sum_band w y = 0
    chi2_0 = float(np.sum(w * y * y))
    t = t - t.min()
    wm = member * w[:, None]

    def power_of(cc, ss, cs, yc, ys):
        det = cc * ss - cs * cs
        ok = det > 1e-10 * cc * ss + 1e-300
        with np.errstate(all="ignore"):
            part = (ss * yc * yc + cc * ys * ys - 2.0 * cs * yc * ys) / np.where(ok, det, 1.0)
        return np.clip(np.where(ok, part, 0.0) / chi2_0, 0.0, 1.0)

    is_grid = hasattr(frequency, "df") and hasattr(frequency, "f_min")
    if is_grid and not chi2_0 > 0:
        return np.zeros(frequency.n)
    if is_grid and fast:
        try:
            one = _trig_sums(t, np.concatenate([wm.T, (w * y)[None, :]]), frequency)  # per band, and with y
            two = _trig_sums(t, w[None, :], frequency, mult=2)[0]  # cos and sin of twice the angle
        except ImportError:
            one = None
        if one is not None:
            band, with_y, total = one[:-1], one[-1], float(w.sum())
            # cos^2 = (1 + cos 2x) / 2, sin^2 = (1 - cos 2x) / 2, cos sin = sin 2x / 2; then the band offsets out
            cc = 0.5 * (total + two.real) - np.sum(band.real**2 / w_band[:, None], 0)
            ss = 0.5 * (total - two.real) - np.sum(band.imag**2 / w_band[:, None], 0)
            cs = 0.5 * two.imag - np.sum(band.real * band.imag / w_band[:, None], 0)
            return power_of(cc, ss, cs, with_y.real, with_y.imag)
    frequency = np.asarray(frequency.frequency if is_grid else frequency, dtype=np.float64)
    power = np.zeros(frequency.size)
    if not chi2_0 > 0:
        return power
    step = max(1, int(chunk // t.size))
    for lo in range(0, frequency.size, step):
        arg = 2.0 * np.pi * frequency[lo : lo + step, None] * t[None, :]
        c, s = np.cos(arg), np.sin(arg)
        c_band, s_band = c @ wm, s @ wm  # [frequency, band]: Sum_band w cos, Sum_band w sin
        # The sums of the fit with the band offsets taken out of cos and sin.
        cc = (c * c) @ w - np.sum(c_band * c_band / w_band, -1)
        ss = (s * s) @ w - np.sum(s_band * s_band / w_band, -1)
        cs = (c * s) @ w - np.sum(c_band * s_band / w_band, -1)
        power[lo : lo + step] = power_of(cc, ss, cs, c @ (w * y), s @ (w * y))
    return power


# --- priors -------------------------------------------------------------------


def read_labels(root: str | Path, split: str = "train") -> dict:
    """The catalogue period and the class names of every star of a split.

    Only these three columns are touched; the light curves are not read.
    Stars without a positive period are left out.
    """
    import pyarrow as pa
    import pyarrow.ipc as ipc

    from period.data import split_files

    periods, fine, coarse = [], [], []
    for path in split_files(root, split):
        with pa.memory_map(str(path), "r") as source:
            for batch in ipc.open_stream(source):
                names = batch.schema.names
                n = batch.num_rows

                def col(name):
                    return batch.column(names.index(name)).to_pylist() if name in names else [None] * n

                periods += col("period")
                fine += col("class_str")
                coarse += col("superclass_str")
    p = np.array([np.nan if x is None else float(x) for x in periods], dtype=np.float64)
    keep = np.isfinite(p) & (p > 0)
    return {
        "period": p[keep],
        "class_str": [c or "" for c, k in zip(fine, keep) if k],
        "superclass_str": [c or "" for c, k in zip(coarse, keep) if k],
    }


def common_periods(periods, k: int = 10, p_min: float = 0.02, p_max: float = 500.0,
                   bin_dex: float = 0.02, min_sep_bins: int = 2) -> np.ndarray:
    """The ``k`` most common periods of a set of stars, most common first.

    A histogram of log10(period) with bins of ``bin_dex`` (0.02 dex is about
    5 % in period). The fullest bin gives the first candidate, then the
    fullest bin that is at least ``min_sep_bins`` bins away from every bin
    already taken, and so on. So two candidates are never neighbours, and a
    wide bump of the histogram gives several of them. A candidate is the
    median period of the stars in its bin. Bins without stars are not used,
    so fewer than ``k`` periods can come back.
    """
    p = np.asarray(periods, dtype=np.float64)
    p = p[np.isfinite(p) & (p >= p_min) & (p <= p_max)]
    if p.size == 0 or k <= 0:
        return np.empty(0)
    lo = math.log10(p_min)
    n_bins = max(1, int(math.ceil((math.log10(p_max) - lo) / bin_dex)))
    idx = np.minimum(((np.log10(p) - lo) / bin_dex).astype(np.int64), n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    out, taken = [], []
    for b in np.argsort(-count, kind="stable"):
        if count[b] == 0 or len(out) >= k:
            break
        if all(abs(int(b) - c) >= min_sep_bins for c in taken):
            taken.append(int(b))
            out.append(float(np.median(p[idx == b])))
    return np.asarray(out, dtype=np.float64)


@dataclass
class Prior:
    """The most common periods of the train split, for all stars and per class."""

    all: np.ndarray
    per_class: dict = field(default_factory=dict)
    class_field: str = "superclass_str"
    n_train: int = 0

    @classmethod
    def from_labels(cls, labels: dict, k: int = 10, p_min: float = 0.02, p_max: float = 500.0,
                    class_field: str = "superclass_str", **kw) -> "Prior":
        p = np.asarray(labels["period"], dtype=np.float64)
        names = np.asarray(labels[class_field], dtype=object)
        per_class = {c: common_periods(p[names == c], k, p_min, p_max, **kw)
                     for c in sorted(set(names.tolist()))}
        return cls(common_periods(p, k, p_min, p_max, **kw), per_class, class_field, int(p.size))

    @classmethod
    def from_root(cls, root, split: str = "train", **kw) -> "Prior":
        return cls.from_labels(read_labels(root, split), **kw)

    def candidates(self, class_name: str | None = None) -> np.ndarray:
        """The candidates of a star. A class that the train split does not have gets the list of all stars."""
        if class_name is None:
            return self.all
        got = self.per_class.get(class_name)
        return self.all if got is None or got.size == 0 else got


# --- the detection limit ------------------------------------------------------

FAP = 0.01
#: The sinusoid is fitted at the catalogue period divided by these numbers; the
#: largest amplitude counts (an eclipsing binary has its sinusoid at P / 2).
HARMONICS = (1, 2)


def n_independent(baseline: float, p_min: float = 0.02, p_max: float = 500.0) -> float:
    """M: the number of independent frequencies, about baseline x frequency range."""
    return max(1.0, float(baseline) * (1.0 / p_min - 1.0 / p_max))


def n_min(amp: float, sigma: float, m: float, fap: float = FAP) -> float:
    """``N_min = 4 ln(M / FAP) (sigma / A)^2``.

    Where it comes from. For white noise of size sigma, the Lomb-Scargle
    power in units of the noise variance, z, follows exp(-z) at one
    frequency. Among M independent frequencies the highest noise peak is
    above z0 with probability about M exp(-z0). So a peak is real at the
    false-alarm level FAP when it is above z0 = ln(M / FAP). A sinusoid of
    amplitude A (half the peak-to-peak range) seen N times gives a peak of
    expected height z = N A^2 / (4 sigma^2). Setting z = z0 gives N_min.

    What it assumes: a sinusoid, white Gaussian noise of one size, sampling
    without strong aliases. A real star breaks all three a little. A sharp
    eclipse has less sinusoid power than its depth suggests. Use the number
    as a guide. inf when the amplitude is zero; NaN when a value is missing.
    """
    if not (np.isfinite(amp) and np.isfinite(sigma) and np.isfinite(m)) or sigma < 0 or m <= 0:
        return float("nan")
    if amp <= 0:
        return float("inf")
    return 4.0 * math.log(m / fap) * (sigma / amp) ** 2


def n_min_finite(amp: float, sigma: float, m: float, fap: float = FAP) -> float:
    """The same limit without the large-N shortcut: ``3 + 2 ln(M / FAP) / ln(1 + A^2 / (2 sigma^2))``.

    :func:`n_min` treats the noise variance as known. With few points it is
    not: it is measured from the same points, and then a noise peak can
    explain a large share of the variance by luck. The normalised
    Lomb-Scargle power p (the share of the variance that the best sinusoid
    explains, between 0 and 1) of pure noise is above p with probability
    ``(1 - p)^((N - 3) / 2)`` at one frequency (Zechmeister and Kuerster
    2009). The expected power of a sinusoid is ``s / (1 + s)`` with
    ``s = A^2 / (2 sigma^2)``. Setting ``M (1 - p)^((N - 3) / 2) = FAP``
    gives the formula. For a weak signal ``ln(1 + s)`` is about ``s`` and
    this is :func:`n_min` plus 3. For a strong signal it is larger: with
    A = 4 sigma, :func:`n_min` says 4 points and this one says 16. The same
    assumptions hold (sinusoid, white noise).
    """
    if not (np.isfinite(amp) and np.isfinite(sigma) and np.isfinite(m)) or sigma < 0 or m <= 0:
        return float("nan")
    if amp <= 0:
        return float("inf")
    if sigma == 0:
        return 3.0
    return 3.0 + 2.0 * math.log(m / fap) / math.log1p(amp**2 / (2.0 * sigma**2))


def sinusoid_fit(bands: dict, period: float) -> dict:
    """Fit one sinusoid of period ``period`` and one offset per band (weighted least squares).

    Returns two noise values and the amplitude that goes with each:

    - ``sigma_err``: the median reported error of the points. This is the
      photometric noise, the sigma of the formula.
    - ``sigma_resid``: the robust scatter of the residuals of the fit
      (1.4826 x MAD, scaled for the fitted parameters). For a star that is
      not a sinusoid (an eclipsing binary, a sawtooth) the residuals still
      hold signal, so this value is too large for such a star. It is right
      when the reported errors are too small.
    - ``amp_raw``: the fitted amplitude. ``amp_err`` and ``amp_resid``: the
      same with the part that noise alone would give taken off
      (``A^2 - 4 sigma^2 / N``, not below 0), for each sigma.
    - ``n``: the number of points.

    The amplitudes and ``sigma_resid`` are NaN when there are too few points.
    """
    names = [b for b in bands if bands[b][0].size]
    nan = float("nan")
    out = {"amp_raw": nan, "amp_err": nan, "amp_resid": nan, "sigma_err": nan, "sigma_resid": nan, "n": 0}
    if not names or not (np.isfinite(period) and period > 0):
        return out
    t = np.concatenate([bands[b][0] for b in names])
    y = np.concatenate([bands[b][1] for b in names])
    e = np.concatenate([bands[b][2] for b in names])
    n, n_par = t.size, len(names) + 2
    err = float(np.median(e))
    out.update(n=int(n), sigma_err=err)
    if n < n_par + 3:
        return out
    arg = 2.0 * np.pi * (t - t.min()) / period
    cols = [np.cos(arg), np.sin(arg)]
    start = 0
    for b in names:
        one = np.zeros(n)
        one[start : start + bands[b][0].size] = 1.0
        start += bands[b][0].size
        cols.append(one)
    design = np.stack(cols, 1)
    w = 1.0 / e
    coef, *_ = np.linalg.lstsq(design * w[:, None], y * w, rcond=None)
    resid = y - design @ coef
    sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid)))) * math.sqrt(n / (n - n_par))
    amp_raw = float(np.hypot(coef[0], coef[1]))
    out.update(amp_raw=amp_raw, sigma_resid=sigma,
               amp_resid=math.sqrt(max(amp_raw**2 - 4.0 * sigma**2 / n, 0.0)),
               amp_err=math.sqrt(max(amp_raw**2 - 4.0 * err**2 / n, 0.0)) if np.isfinite(err) else nan)
    return out


def signal_and_noise(bands: dict, period: float, harmonics: Sequence[int] = HARMONICS) -> dict:
    """The amplitude and the two noise values of a star, from a sinusoid fit at the catalogue period.

    The fit is done at ``period / h`` for every ``h`` of ``harmonics`` and the
    one with the largest fitted amplitude is kept (key ``harmonic``).
    """
    best = None
    for h in harmonics:
        fit = sinusoid_fit(bands, period / h)
        fit["harmonic"] = int(h)
        if best is None or (np.isfinite(fit["amp_raw"]) and not fit["amp_raw"] <= best["amp_raw"]):
            best = fit
    return best


#: The two noise values of the limit: the name, and the ending of the keys.
#: The reported error is the main one.
NOISES = (("err", ""), ("resid", "_resid"))


def detection_limits(rows, p_min: float = 0.02, p_max: float = 500.0, fap: float = FAP,
                     harmonics: Sequence[int] = HARMONICS) -> dict:
    """N_min for every row of a points file, for two noise values.

    The amplitude and the noise are measured ONCE per star, on its row with
    the most points (usually "all"), and used for every N of the star. Only M
    changes with the row (its own baseline).

    The limit is worked out twice (see :func:`sinusoid_fit`):

    - ``n_min``, ``n_min_finite``: sigma is the median reported error. This
      is the main form.
    - ``n_min_resid``, ``n_min_finite_resid``: sigma is the scatter of the
      residuals of the sinusoid fit. It is larger for stars that are not
      sinusoids, so it gives a larger limit and puts more rows below it.

    Returns ``{(gaia_id, n_obs): dict(n, m, harmonic, amp_raw, amp_err,
    amp_resid, sigma_err, sigma_resid, n_min, n_min_finite, n_min_resid,
    n_min_finite_resid)}``.
    """
    largest: dict = {}
    for row in rows:
        if row.gaia_id not in largest or row.n_points > largest[row.gaia_id].n_points:
            largest[row.gaia_id] = row
    fits = {gid: signal_and_noise(row.bands, row.period, harmonics) for gid, row in largest.items()}
    out = {}
    for row in rows:
        fit = fits[row.gaia_id]
        m = n_independent(row.baseline, p_min, p_max) if row.baseline > 0 else float("nan")
        one = {"n": row.n_points, "m": m, "harmonic": fit["harmonic"], "amp_raw": fit["amp_raw"]}
        for noise, end in NOISES:
            amp, sigma = fit["amp_" + noise], fit["sigma_" + noise]
            one.update({"amp_" + noise: amp, "sigma_" + noise: sigma, "n_min" + end: n_min(amp, sigma, m, fap),
                        "n_min_finite" + end: n_min_finite(amp, sigma, m, fap)})
        out[(row.gaia_id, row.n_obs)] = one
    return out
