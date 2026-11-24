"""One wrapper per baseline.

Every wrapper takes the bands of one star, a grid and ``k``. It returns the
top-k candidate periods (distinct peaks, best first), their scores and the
seconds spent. Call them through :func:`run_method`, which also catches the
error of a method that fails on a star.

Bands: ``{band name: (mjd, mag, err)}`` as :mod:`period.data` gives them.
Values are magnitudes and are passed to the tools as magnitudes (cuPeriod's
BLS turns them into flux itself; the other methods do not care).

Single-band methods use the band with the most points ("the best band").
Multi-band methods (name ends with ``_mb``) use every band with at least
``MIN_POINTS`` points.

Methods (the name on the left is the name in files and on the command line):

    nifty_ls        nifty-ls Lomb-Scargle, best band
    nifty_ls_mb     nifty-ls Lomb-Scargle per band, then the weighted sum of
                    the band powers (weight: the chi2 of the band around its
                    mean; the multi-phase rule of VanderPlas & Ivezic 2015)
    nifty_ls_n2     nifty-ls with 2 Fourier terms (chi2 backend), best band
    nifty_ls_n3     nifty-ls with 3 Fourier terms (chi2 backend), best band
    gls             cuPeriod generalised Lomb-Scargle, best band
    gls_mb          cuPeriod multi-band GLS (one sinusoid, an offset per band)
    mhaov           cuPeriod multi-harmonic analysis of variance
    pdm             cuPeriod phase dispersion minimisation   (low is good)
    ce              cuPeriod conditional entropy             (low is good)
    stringlength    cuPeriod string length                   (low is good)
    supersmoother   cuPeriod SuperSmoother
    bls             cuPeriod box least squares
    mhaov_mb, pdm_mb, ce_mb, stringlength_mb, supersmoother_mb, bls_mb
                    the multi-band forms of the same cuPeriod methods

Scores are the raw statistic of the tool. For pdm, ce and stringlength a low
value is good; the list is still ordered best first.

Peaks: cuPeriod methods use cuPeriod's own picker (``best_periods``: local
maxima at least 3 Rayleigh widths apart). nifty-ls has none, so it uses
:func:`period.peaks.pick_peaks`.

Refinement: the pickers return grid points. Each candidate is then moved to
the top of the parabola through the peak sample and its two neighbours
(:func:`period.peaks.refine_peaks`), so a candidate is not tied to the grid.
The score stays the value at the grid point. ``refine=False`` turns this off.

Seconds: the periodogram, the peak picking and the refinement. Building the grid array is
not counted (it is shared by all methods of a star).
"""

from __future__ import annotations

import functools
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from period.grid import FreqGrid
from period.peaks import pick_peaks, refine_peaks

MIN_POINTS = 10  # fewer points in a band: the band is not used

# name -> (cuPeriod method name, multi-band)
_CUPERIOD = {
    "gls": ("GLS", False),
    "mhaov": ("MHAOV", False),
    "pdm": ("PDM", False),
    "ce": ("CE", False),
    "stringlength": ("STRINGLENGTH", False),
    "supersmoother": ("SUPERSMOOTHER", False),
    "bls": ("BLS", False),
    "gls_mb": ("GLS", True),
    "mhaov_mb": ("MHAOV", True),
    "pdm_mb": ("PDM", True),
    "ce_mb": ("CE", True),
    "stringlength_mb": ("STRINGLENGTH", True),
    "supersmoother_mb": ("SUPERSMOOTHER", True),
    "bls_mb": ("BLS", True),
}
# name -> (number of Fourier terms, multi-band)
_NIFTY = {
    "nifty_ls": (1, False),
    "nifty_ls_mb": (1, True),
    "nifty_ls_n2": (2, False),
    "nifty_ls_n3": (3, False),
}
METHODS = tuple(_NIFTY) + tuple(_CUPERIOD)
#: A low score is good for these.
LOW_IS_GOOD = ("pdm", "ce", "stringlength", "pdm_mb", "ce_mb", "stringlength_mb")
#: A fast set for a first look.
FAST = ("nifty_ls", "nifty_ls_mb", "gls", "gls_mb", "pdm", "ce", "mhaov")


@dataclass
class Result:
    """What one method found for one star."""

    method: str
    periods: np.ndarray = field(default_factory=lambda: np.empty(0))  # days, best first
    scores: np.ndarray = field(default_factory=lambda: np.empty(0))
    seconds: float = float("nan")
    band: str = ""  # the band(s) used, joined with "+"
    n_points: int = 0
    n_freq: int = 0
    backend: str = ""  # the backend that really ran
    error: str = ""  # empty when the method ran

    @property
    def ok(self) -> bool:
        return not self.error


def best_band(bands: dict) -> str:
    """The name of the band with the most points (the first one on a tie)."""
    if not bands:
        raise ValueError("the star has no band")
    return max(bands, key=lambda b: bands[b][0].size)


def _usable(bands: dict) -> dict:
    return {b: v for b, v in bands.items() if v[0].size >= MIN_POINTS}


def _t0(bands: dict) -> float:
    return min(float(v[0].min()) for v in bands.values() if v[0].size)


def _is_freq_grid(grid) -> bool:
    return isinstance(grid, FreqGrid)


@functools.lru_cache(maxsize=4)
def _cup_freq_grid(grid: FreqGrid):
    import cuperiod as cup

    return cup.GridSpec("frequency", grid.frequency, uniform=True)


def _cup_grid(grid):
    """Our grid as a cuPeriod GridSpec. An array is read as periods in days."""
    import cuperiod as cup

    if _is_freq_grid(grid):
        return _cup_freq_grid(grid)
    return cup.GridSpec("period", np.sort(np.asarray(grid, dtype=np.float64)))


def _grid_size(grid) -> int:
    return grid.n if _is_freq_grid(grid) else int(np.size(grid))


def _run_cuperiod(name: str, bands: dict, grid, k: int, backend: str, refine: bool = True) -> Result:
    import cuperiod as cup

    cup_name, multi = _CUPERIOD[name]
    t0 = _t0(bands)

    def curve(b):
        t, y, e = bands[b]
        return cup.LightCurve.from_arrays(t - t0, y, e, domain="magnitude")

    if multi:
        use = _usable(bands)
        if not use:
            raise ValueError(f"no band with at least {MIN_POINTS} points")
        names = list(use)
    else:
        names = [best_band(bands)]
    # One band left: the multi-band form is the single-band method.
    data = curve(names[0]) if len(names) == 1 else cup.MultiBandLightCurve.from_light_curves(
        {b: curve(b) for b in names}
    )
    spec = _cup_grid(grid)
    start = time.perf_counter()
    pg = cup.periodogram(data, method=cup_name, backend=backend, grid=spec)
    peaks = pg.best_periods(k)
    freqs = np.array([p.frequency for p in peaks], dtype=np.float64)
    if refine and freqs.size:
        # The peaks are grid samples: find them again in the (sorted) grid.
        grid_f = np.asarray(pg.frequency, dtype=np.float64)
        idx = np.clip(np.searchsorted(grid_f, freqs), 1, grid_f.size - 1)
        idx = np.where(np.abs(grid_f[idx - 1] - freqs) < np.abs(grid_f[idx] - freqs), idx - 1, idx)
        freqs = refine_peaks(grid_f, np.asarray(pg.power, dtype=np.float64), idx)
    seconds = time.perf_counter() - start
    return Result(
        method=name,
        periods=1.0 / freqs,
        scores=np.array([p.power for p in peaks], dtype=np.float64),
        seconds=seconds,
        band="+".join(names),
        n_points=int(sum(bands[b][0].size for b in names)),
        n_freq=int(pg.frequency.size),
        backend=str(pg.backend),
    )


def nifty_backend(backend: str, nterms: int = 1) -> str:
    """The nifty-ls backend name for "cpu" or "gpu"."""
    if backend not in ("cpu", "gpu"):
        raise ValueError(f"backend must be 'cpu' or 'gpu', got {backend!r}")
    base = "finufft" if backend == "cpu" else "cufinufft"
    return base if nterms == 1 else base + "_chi2"


def _run_nifty(name: str, bands: dict, grid, k: int, backend: str, refine: bool = True) -> Result:
    import nifty_ls

    if not _is_freq_grid(grid):
        raise ValueError("nifty-ls needs the evenly spaced frequency grid (a FreqGrid)")
    nterms, multi = _NIFTY[name]
    use = _usable(bands)
    names = list(use) if multi else [best_band(bands)]
    if not names or any(b not in use for b in names):
        raise ValueError(f"fewer than {MIN_POINTS} points")
    t0 = _t0(bands)
    be = nifty_backend(backend, nterms)
    start = time.perf_counter()
    total, weight_sum = None, 0.0
    for b in names:
        t, y, e = bands[b]
        res = nifty_ls.lombscargle(
            np.ascontiguousarray(t - t0),
            np.ascontiguousarray(y),
            np.ascontiguousarray(e),
            fmin=grid.f_min,
            fmax=grid.f_max,
            Nf=grid.n,
            nterms=nterms,
            backend=be,
        )
        power = np.asarray(res.power, dtype=np.float64)
        if len(names) == 1:
            total, weight_sum = power, 1.0
            break
        # chi2 of the band around its weighted mean: the weight of the band.
        w = 1.0 / e**2
        chi2_0 = float(np.sum(w * (y - np.sum(w * y) / np.sum(w)) ** 2))
        total = chi2_0 * power if total is None else total + chi2_0 * power
        weight_sum += chi2_0
    total = total / weight_sum if weight_sum > 0 else total
    freq = grid.frequency
    idx = pick_peaks(freq, total, k, baseline=grid.baseline)
    peak_f = refine_peaks(freq, total, idx) if refine else freq[idx]
    seconds = time.perf_counter() - start
    return Result(
        method=name,
        periods=1.0 / peak_f,
        scores=total[idx],
        seconds=seconds,
        band="+".join(names),
        n_points=int(sum(bands[b][0].size for b in names)),
        n_freq=grid.n,
        backend=be,
    )


def run_method(
    name: str, bands: dict, grid, k: int = 10, backend: str = "cpu", refine: bool = True
) -> Result:
    """Run one baseline on one star. A failure is recorded, not raised.

    Args:
        name: One of :data:`METHODS`.
        bands: ``{band: (mjd, mag, err)}``.
        grid: A :class:`period.grid.FreqGrid` (the common grid), or an array
            of periods in days (cuPeriod methods only).
        k: The number of candidate periods wanted.
        backend: ``"cpu"`` or ``"gpu"``.
        refine: Move each candidate off the grid with a parabola through the
            peak (see :func:`period.peaks.refine_peaks`).
    """
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; choose from {', '.join(METHODS)}")
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if name in _NIFTY:
                return _run_nifty(name, bands, grid, k, backend, refine)
            return _run_cuperiod(name, bands, grid, k, backend, refine)
    except Exception as exc:  # the run goes on with the next star
        return Result(
            method=name,
            seconds=time.perf_counter() - start,
            n_points=int(sum(v[0].size for v in bands.values())),
            n_freq=_grid_size(grid),
            error=f"{type(exc).__name__}: {exc}"[:500],
        )


def parse_methods(text: str) -> list[str]:
    """Method names from a comma list. ``all`` and ``fast`` are short forms."""
    out: list[str] = []
    for part in text.replace(" ", ",").split(","):
        part = part.strip().lower()
        if not part:
            continue
        names = METHODS if part == "all" else FAST if part == "fast" else (part,)
        for n in names:
            if n not in METHODS:
                raise KeyError(f"unknown method {n!r}; choose from {', '.join(METHODS)}")
            if n not in out:
                out.append(n)
    return out
