"""The trial-frequency grid of a star.

Every method searches the same period range ``[p_min, p_max]`` on the same
grid: evenly spaced in frequency from ``1 / p_max`` to ``1 / p_min`` with the
step ``1 / (oversample * baseline)``. The baseline is the time between the
first and the last point of the star (over all bands that are used).

The grid has at most ``max_freq`` frequencies. When the rule above asks for
more, the step is made larger so that the grid has exactly ``max_freq``
points. The grid then says so (``capped`` is True and ``oversample_eff`` is
the oversampling that resulted).

Why not the default grid of cuPeriod: for survey cadence its default grid
stops near 1 cycle per day, and many of our stars have periods below one day.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

P_MIN = 0.02  # days
P_MAX = 500.0  # days
OVERSAMPLE = 5.0
MAX_FREQ = 2_000_000


@dataclass(frozen=True)
class FreqGrid:
    """An evenly spaced frequency grid: ``f_min + df * arange(n)`` (cycles per day)."""

    f_min: float
    df: float
    n: int
    baseline: float  # days
    oversample: float  # the oversampling that was asked for
    capped: bool = False  # True when max_freq made the step larger

    @property
    def f_max(self) -> float:
        return self.f_min + self.df * (self.n - 1)

    @property
    def p_min(self) -> float:
        return 1.0 / self.f_max

    @property
    def p_max(self) -> float:
        return 1.0 / self.f_min

    @property
    def oversample_eff(self) -> float:
        """Grid points per Rayleigh width ``1 / baseline`` that the grid really has."""
        return 1.0 / (self.df * self.baseline)

    @property
    def frequency(self) -> np.ndarray:
        return self.f_min + self.df * np.arange(self.n, dtype=np.float64)

    def describe(self) -> str:
        """One line about the grid; it says clearly when the cap was hit."""
        text = (
            f"{self.n:,} frequencies, {self.f_min:.6g} to {self.f_max:.6g} c/d "
            f"(periods {self.p_min:.4g} to {self.p_max:.4g} d), step {self.df:.3g} c/d, "
            f"baseline {self.baseline:.1f} d, {self.oversample_eff:.2f} points per peak"
        )
        if self.capped:
            text += (
                f"  [CAP HIT: {self.oversample:g} points per peak were asked for, "
                f"the grid has {self.oversample_eff:.2f}]"
            )
        return text


def frequency_grid(
    baseline: float,
    p_min: float = P_MIN,
    p_max: float = P_MAX,
    oversample: float = OVERSAMPLE,
    max_freq: int = MAX_FREQ,
) -> FreqGrid:
    """The common grid for a star with this baseline (days).

    Args:
        baseline: Days between the first and the last point of the star.
        p_min, p_max: The period range in days.
        oversample: Grid points per Rayleigh width ``1 / baseline``.
        max_freq: The largest number of frequencies. When the rule gives more,
            the step grows and ``capped`` is set.
    """
    if not (math.isfinite(baseline) and baseline > 0):
        raise ValueError(f"the baseline must be positive, got {baseline}")
    if not 0 < p_min < p_max:
        raise ValueError(f"need 0 < p_min < p_max, got {p_min}, {p_max}")
    if max_freq < 2:
        raise ValueError("max_freq must be at least 2")
    f_min, f_max = 1.0 / p_max, 1.0 / p_min
    df = 1.0 / (oversample * baseline)
    n = int(math.ceil((f_max - f_min) / df)) + 1
    capped = n > max_freq
    if capped:
        n = int(max_freq)
        df = (f_max - f_min) / (n - 1)
    return FreqGrid(f_min, df, max(n, 2), float(baseline), float(oversample), capped)


def log_period_grid(p_min: float = P_MIN, p_max: float = P_MAX, n: int = 100_000) -> np.ndarray:
    """``n`` periods from ``p_min`` to ``p_max`` with a constant ratio between neighbours.

    The cuPeriod wrappers take this grid too (as a period grid). nifty-ls does
    not: it needs the evenly spaced frequency grid.
    """
    if not 0 < p_min < p_max:
        raise ValueError(f"need 0 < p_min < p_max, got {p_min}, {p_max}")
    if n < 2:
        raise ValueError("n must be at least 2")
    return np.geomspace(p_min, p_max, int(n))
