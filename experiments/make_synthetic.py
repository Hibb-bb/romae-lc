"""A simple synthetic set of periodic signals on REAL observation times, in the format of PC_matches.

Every synthetic star borrows the observation times, the error bars and the median magnitude of one real
star of a survey (``--source``, for example ZTFxPC). Only the brightness is made up:

    mag(t) = median + A * shape(phase(t)) * band factor + Gaussian noise with the real error bars

So the sampling and the noise level are those of the real survey, and the period and the wave shape are
known exactly. The result is a Hugging Face ``DatasetDict`` on disk with the columns that
``src.load_pc`` reads (``lightcurve.<band>.{mjd, mag, mag_unc, clean, length}``, ``period``, ``class_str``,
``superclass_str``, ``gaia_dr3_source_id``), so every evaluation runs on it as on a real survey.
``class_str`` is the name of the shape. Extra columns: ``amplitude`` (peak to peak, mag), ``snr``
(amplitude / median error), ``n_cycles`` (time span / period), ``source_star`` and the shape parameters.

Shapes (``SHAPES``; each is a function of the phase in [0, 1) with peak-to-peak 1, larger = fainter):

  sine          one sine
  harmonics     a sine plus 2 to 4 harmonics with random size and phase (a smooth wave of any form)
  sawtooth      fast brightening, slow fading (RR Lyrae ab, Cepheid); the rise takes 10 to 35 % of the cycle
  triangle      a symmetric triangle wave
  square        two flat levels; the low level lasts 20 to 80 % of the cycle
  pulse         a narrow brightening once per cycle (width 2 to 10 % of the cycle)
  transit       one narrow box dip per cycle (width 2 to 10 %)
  eclipse       two dips half a cycle apart, the second 20 to 80 % as deep (a detached binary)
  contact       two rounded minima per cycle of slightly different depth (a contact binary); the period is
                the full cycle, so half of it is the natural mistake
  twin          two EQUAL dips half a cycle apart. The data cannot tell P from P / 2; the label is the full
                cycle by convention. Kept apart to measure what a method does with a true tie.
  double        ellipsoidal: mostly the second harmonic, with a small first harmonic
  modulated     a sine whose amplitude changes slowly (a second period 10 to 50 times longer)
  two_periods   two sines with unrelated periods; the label is the stronger one (the weaker has 30 to 70 %)
  quasi         a sine whose phase drifts (a random walk of about 0.1 to 0.3 cycles over the time span)
  trend         a sine on a slow trend as large as 1 to 3 amplitudes over the time span
  clock         the Clock Model of GMPDA (Barnett et al., arXiv:2201.07896, github.com/nnaisense/gmpda): events
                at ``i * P + eps_i`` with independent ``eps_i ~ N(0, sigma^2)``; the jitter does NOT add up.
                Here every event is a narrow dip (width 3 to 10 % of P), and sigma is 2 to 15 % of P.
  clock_noise   the same with false events: ``beta`` times as many extra dips at uniform random times
                (their noise level beta, here 0.1 to 1)
  random_walk   the Random Walk Model of the same paper: ``s_(i+1) = s_i + N(P, sigma^2)``; the jitter adds
                up, so the phase is lost over many cycles. sigma is 0.5 to 5 % of P.

and, with ``--noise``, stars with NO signal (``class_str`` = ``noise`` or ``noise_trend``) for false alarms.
They get the period 1.0 so that the loader keeps them; it means nothing.

    python -m experiments.make_synthetic --source /projects/bfrf/data/PC_matches/ZTFxPC --out /projects/bfrf/hibb/synthetic/SYN-ZTF-v0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TWO_PI = 2 * np.pi


def _unit(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Scale so that the shape has peak-to-peak 1 on a fine phase grid ``ref`` (its values there)."""
    span = float(ref.max() - ref.min())
    return (y - ref.min()) / span if span > 0 else y * 0.0


def _dip(ph, centre, width):
    """A smooth dip of full width about ``width`` cycles at phase ``centre`` (1 at the middle)."""
    d = (ph - centre + 0.5) % 1.0 - 0.5
    return np.exp(-0.5 * (d / (width / 2.355)) ** 2)


def make_shape(name: str, rng: np.random.Generator):
    """``(function of the phase, parameters)`` for one star. Larger values are fainter (magnitudes)."""
    grid = np.linspace(0, 1, 2000, endpoint=False)
    par: dict = {}
    if name == "sine":
        f = lambda p: np.sin(TWO_PI * p)
    elif name == "harmonics":
        k = int(rng.integers(2, 5))
        amp = rng.uniform(0.15, 0.6, k) / np.arange(2, k + 2) ** 0.5
        phi = rng.uniform(0, TWO_PI, k)
        par = dict(n_harmonics=k)
        f = lambda p: np.sin(TWO_PI * p) + sum(a * np.sin(TWO_PI * (j + 2) * p + q) for j, (a, q) in enumerate(zip(amp, phi)))
    elif name == "sawtooth":
        rise = float(rng.uniform(0.10, 0.35))
        par = dict(rise=rise)
        f = lambda p: np.where(p % 1 < rise, 1 - (p % 1) / rise, ((p % 1) - rise) / (1 - rise))  # fast brightening = mag falls fast
    elif name == "triangle":
        f = lambda p: 2 * np.abs((p % 1) - 0.5)
    elif name == "square":
        duty = float(rng.uniform(0.2, 0.8))
        par = dict(duty=duty)
        f = lambda p: ((p % 1) < duty).astype(float)
    elif name == "pulse":
        w = float(rng.uniform(0.02, 0.10))
        par = dict(width=w)
        f = lambda p: -_dip(p % 1, 0.5, w)
    elif name == "transit":
        w = float(rng.uniform(0.02, 0.10))
        par = dict(width=w)
        f = lambda p: (np.abs((p % 1) - 0.5) < w / 2).astype(float)
    elif name in ("eclipse", "twin"):
        w = float(rng.uniform(0.03, 0.12))
        second = 1.0 if name == "twin" else float(rng.uniform(0.2, 0.8))
        par = dict(width=w, second_depth=second)
        f = lambda p: _dip(p % 1, 0.25, w) + second * _dip(p % 1, 0.75, w)
    elif name == "contact":
        second = float(rng.uniform(0.75, 0.95))
        par = dict(second_depth=second)
        f = lambda p: np.where((p % 1) < 0.5, 1.0, second) * np.abs(np.cos(TWO_PI * p)) ** 1.5
    elif name == "double":
        a1 = float(rng.uniform(0.05, 0.3))
        q = float(rng.uniform(0, TWO_PI))
        par = dict(first_harmonic=a1)
        f = lambda p: np.cos(2 * TWO_PI * p) + a1 * np.cos(TWO_PI * p + q)
    else:
        raise ValueError(f"unknown shape {name!r}")
    ref = f(grid)
    return (lambda p: _unit(f(p), ref)), par


#: The shapes that are a fixed function of the phase.
PHASE_SHAPES = ("sine", "harmonics", "sawtooth", "triangle", "square", "pulse", "transit", "eclipse", "contact", "twin", "double")
#: The shapes that also depend on the time itself.
TIME_SHAPES = ("modulated", "two_periods", "quasi", "trend", "clock", "clock_noise", "random_walk")
SHAPES = PHASE_SHAPES + TIME_SHAPES
NOISE = ("noise", "noise_trend")


def signal(name: str, t: np.ndarray, period: float, span: float, rng: np.random.Generator):
    """``(values with peak-to-peak about 1 at times t, parameters)``. ``t`` in days from the first point."""
    ph0 = float(rng.uniform())
    ph = t / period + ph0
    if name in PHASE_SHAPES:
        f, par = make_shape(name, rng)
        return f(ph), par
    if name == "modulated":
        ratio = float(rng.uniform(10, 50))
        depth = float(rng.uniform(0.3, 0.8))
        env = 1 - depth * 0.5 * (1 + np.sin(TWO_PI * t / (period * ratio) + rng.uniform(0, TWO_PI)))
        return 0.5 * env * np.sin(TWO_PI * ph), dict(modulation_ratio=ratio, modulation_depth=depth)
    if name == "two_periods":
        ratio = float(np.exp(rng.uniform(np.log(1.3), np.log(8))) ** rng.choice([-1, 1]))
        weak = float(rng.uniform(0.3, 0.7))
        y = np.sin(TWO_PI * ph) + weak * np.sin(TWO_PI * t / (period * ratio) + rng.uniform(0, TWO_PI))
        return 0.5 * y / (1 + weak), dict(second_period=period * ratio, second_amplitude=weak)
    if name == "quasi":
        drift = float(rng.uniform(0.1, 0.3))
        order = np.argsort(t)
        steps = rng.normal(0, 1, t.size) * np.sqrt(np.diff(t[order], prepend=t[order][0]) / max(span, 1e-9))
        walk = np.empty(t.size)
        walk[order] = np.cumsum(steps) * drift
        return 0.5 * np.sin(TWO_PI * (ph + walk)), dict(phase_drift=drift)
    if name == "trend":
        size = float(rng.uniform(1, 3)) * rng.choice([-1, 1])
        return 0.5 * np.sin(TWO_PI * ph) + size * (t / max(span, 1e-9) - 0.5), dict(trend=size)
    if name in ("clock", "clock_noise", "random_walk"):
        width = float(rng.uniform(0.03, 0.10)) * period / 2.355
        n = int(np.ceil(span / period)) + 4
        if name == "random_walk":
            sigma = float(rng.uniform(0.005, 0.05))
            events = (ph0 - 2) * period + np.cumsum(rng.normal(period, sigma * period, int(n * 1.2) + 8))
        else:
            sigma = float(rng.uniform(0.02, 0.15))
            events = np.sort((np.arange(n) - 2 + ph0) * period + rng.normal(0, sigma * period, n))
        par = dict(jitter=sigma, dip_width=width / period * 2.355)
        if name == "clock_noise":
            beta = float(rng.uniform(0.1, 1.0))
            n_false = int(round(beta * (span / period)))
            events = np.sort(np.concatenate([events, rng.uniform(0, max(span, period), n_false)]))
            par["beta"] = beta
        j = np.searchsorted(events, t)
        y = np.zeros_like(t)
        for k in range(-3, 3):  # the dips are narrow: only the nearest events matter
            e = events[np.clip(j + k, 0, events.size - 1)]
            y += np.where((j + k >= 0) & (j + k < events.size), np.exp(-0.5 * ((t - e) / width) ** 2), 0.0)
        return np.minimum(y, 1.5), par
    if name == "noise":
        return np.zeros_like(t), {}
    if name == "noise_trend":
        size = float(rng.uniform(1, 3)) * rng.choice([-1, 1])
        return size * (t / max(span, 1e-9) - 0.5), dict(trend=size)
    raise ValueError(f"unknown shape {name!r}")


def real_stars(source: str, split: str, max_stars: int | None, min_points: int) -> tuple[list[dict], list[str]]:
    """The clean points of the real stars of one split: ``[{id, bands: {band: (mjd, err, median mag)}}]``."""
    import datasets

    ds = datasets.load_from_disk(source)[split]
    if max_stars:
        ds = ds.select(range(min(max_stars, len(ds))))
    names = list(ds.features["lightcurve"].keys())
    ids = ds["gaia_dr3_source_id"] if "gaia_dr3_source_id" in ds.column_names else [str(i) for i in range(len(ds))]
    out = []
    for i, lc in enumerate(ds["lightcurve"]):
        bands, n = {}, 0
        for b in names:
            x = lc.get(b) or {}
            t = np.asarray(x.get("mjd") or [], dtype=np.float64)
            m = np.asarray(x.get("mag") or [], dtype=np.float64)
            e = np.asarray(x.get("mag_unc") or [], dtype=np.float64)
            if t.size == 0:
                continue
            keep = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
            c = x.get("clean")
            if c is not None and len(c) == t.size:
                keep &= np.asarray([bool(v) if v is not None else True for v in c])
            if keep.sum() == 0:
                continue
            bands[b] = (t[keep], e[keep], float(np.median(m[keep])))
            n += int(keep.sum())
        if n >= min_points:
            out.append(dict(id=str(ids[i]), bands=bands))
    return out, names


def make_split(stars, names, shapes, per_shape: int, p_range, snr_range, seed: int, tag: str) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for name in shapes:
        for k in range(per_shape):
            star = stars[int(rng.integers(len(stars)))]
            t_all = np.concatenate([v[0] for v in star["bands"].values()])
            e_all = np.concatenate([v[1] for v in star["bands"].values()])
            t0, span = float(t_all.min()), float(t_all.max() - t_all.min())
            period = float(np.exp(rng.uniform(np.log(p_range[0]), np.log(p_range[1]))))
            snr = float(np.exp(rng.uniform(np.log(snr_range[0]), np.log(snr_range[1]))))
            amplitude = 0.0 if name in NOISE and name == "noise" else snr * float(np.median(e_all))
            # one draw of the shape for the star: the same wave in every band, with a band factor
            lens = [v[0].size for v in star["bands"].values()]
            y_all, par = signal(name, t_all - t0, period, span, rng)
            lc, lo = {}, 0
            for b in names:
                if b not in star["bands"]:
                    lc[b] = dict(mjd=[], mag=[], mag_unc=[], clean=[], length=0)
                    continue
                t, e, med = star["bands"][b]
                factor = float(rng.uniform(0.7, 1.0))
                y = y_all[lo : lo + t.size]
                lo += t.size
                scale = amplitude if name != "noise_trend" else snr * float(np.median(e_all))
                mag = med + scale * factor * y + rng.normal(0, 1, t.size) * e
                lc[b] = dict(mjd=t.tolist(), mag=mag.tolist(), mag_unc=e.tolist(), clean=[True] * t.size, length=int(t.size))
            assert lo == sum(lens)
            rows.append(dict(
                sourceid=f"SYN_{tag}_{name}_{k:05d}", lightcurve=lc, period=1.0 if name in NOISE else period,
                class_str=name, superclass_str=name, gaia_dr3_source_id=f"syn-{tag}-{name}-{k:05d}",
                source_catalog="synthetic", split=tag, source_star=star["id"], amplitude=float(amplitude), snr=snr,
                n_cycles=float(span / period), n_points=int(sum(lens)), shape_params=json.dumps(par),
            ))  # fmt: skip
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="a PC_matches sub-dataset whose observation times and errors are borrowed")
    p.add_argument("--out", required=True, help="folder of the new dataset")
    p.add_argument("--splits", nargs="+", default=["validation", "test"], help="the split of the source gives the times of the same split here")
    p.add_argument("--per-shape", type=int, default=500, help="stars per shape and split")
    p.add_argument("--shapes", nargs="+", default=list(SHAPES))
    p.add_argument("--noise", action="store_true", help="add the stars without a signal (noise, noise_trend)")
    p.add_argument("--p-min", type=float, default=0.05, help="shortest period, days")
    p.add_argument("--p-max", type=float, default=100.0, help="longest period, days (log-uniform between the two)")
    p.add_argument("--snr", type=float, nargs=2, default=[1.0, 30.0], help="amplitude / median error, log-uniform between the two")
    p.add_argument("--max-source-stars", type=int, default=None)
    p.add_argument("--min-points", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    import datasets

    shapes = list(a.shapes) + (list(NOISE) if a.noise else [])
    out = {}
    for j, split in enumerate(a.splits):
        stars, names = real_stars(a.source, split, a.max_source_stars, a.min_points)
        rows = make_split(stars, names, shapes, a.per_shape, (a.p_min, a.p_max), a.snr, a.seed + 1000 * j, split)
        out[split] = datasets.Dataset.from_list(rows)
        print(f"{split}: {len(rows)} synthetic stars on the times of {len(stars)} real stars, bands {names}", flush=True)
    dd = datasets.DatasetDict(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    dd.save_to_disk(a.out)
    Path(a.out, "README.json").write_text(json.dumps(dict(vars(a), shapes=shapes), indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
