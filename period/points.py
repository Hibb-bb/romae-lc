"""Read the POINTS file of the sparse test.

The main environment writes it (``experiments.eval.period_windows``): one row
per (star, N) with the chosen points of one 250-day window in raw units.
The model ran on exactly these points, so the classical tools must too.

Columns that are read:

    gaia_id, class_str, superclass_str   string
    period_true                          float64, days
    survey                               string, the surveys of the points
    n_obs                                string: the N of the row, "16" ... or "all"
    n_points                             int64: the number of points of the row
    window_start                         float64, MJD
    mjd, mag, mag_err                    list<float64>: days, magnitudes
    band                                 list<string>: the band name of each point

Notes about the file are in the parquet metadata under ``period_meta``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from period.data import Band, baseline_of
from period.io import META_KEY

NEEDED = ("gaia_id", "period_true", "n_obs", "mjd", "mag", "mag_err", "band")


@dataclass
class PointRow:
    """One (star, N) row: the labels and the chosen points per band."""

    gaia_id: str
    n_obs: str  # "16", ..., "all"
    period: float  # the catalogue period, days
    class_str: str = ""
    superclass_str: str = ""
    survey: str = ""
    window_start: float = float("nan")
    bands: dict[str, Band] = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return int(sum(b[0].size for b in self.bands.values()))

    @property
    def baseline(self) -> float:
        """Days between the first and the last point of the row."""
        return baseline_of(self.bands)


def split_bands(mjd, mag, err, band) -> dict[str, Band]:
    """Flat point lists -> ``{band: (mjd, mag, err)}``: bands in name order, points sorted by time."""
    mjd = np.asarray(mjd, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    names = np.asarray(band, dtype=object)
    out = {}
    for name in sorted(set(names.tolist())):
        sel = np.flatnonzero(names == name)
        sel = sel[np.argsort(mjd[sel], kind="stable")]
        out[str(name)] = (mjd[sel], mag[sel], err[sel])
    return out


def read_points(path: str | Path) -> tuple[list[PointRow], dict]:
    """All rows of a points file, in file order (star by star), and its notes."""
    import pyarrow.parquet as pq

    table = pq.read_table(str(path))
    missing = [c for c in NEEDED if c not in table.column_names]
    if missing:
        raise ValueError(f"{path}: not a points file, missing columns {missing}")
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    n = table.num_rows

    def col(name, default):
        return cols.get(name, [default] * n)

    rows = []
    for i in range(n):
        rows.append(PointRow(
            gaia_id=str(cols["gaia_id"][i]),
            n_obs=str(cols["n_obs"][i]),
            period=float(cols["period_true"][i]),
            class_str=col("class_str", "")[i] or "",
            superclass_str=col("superclass_str", "")[i] or "",
            survey=col("survey", "")[i] or "",
            window_start=float(col("window_start", float("nan"))[i]),
            bands=split_bands(cols["mjd"][i], cols["mag"][i], cols["mag_err"][i], cols["band"][i]),
        ))
    meta = table.schema.metadata or {}
    return rows, json.loads(meta[META_KEY]) if META_KEY in meta else {}


def points_id(path: str | Path) -> str:
    """A hash of the points of a points file: the stars, the N labels and every
    time, magnitude, error and band, in file order.

    ``experiments.eval.period_windows.points_id`` works out the same value from
    its rows and puts it in the notes of the model's candidates file.
    ``period.run_points`` puts this one in the notes of the classical file. So
    ``period.score`` can tell whether a candidates file was made from the
    points file it is scored with. Keep the two functions alike.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(str(path), columns=["gaia_id", "n_obs", "mjd", "mag", "mag_err", "band"])
    h = hashlib.sha1()
    for key in ("gaia_id", "n_obs"):
        h.update("\n".join(str(x) for x in table.column(key).to_pylist()).encode() + b"\0")
    lists = {key: table.column(key).combine_chunks() for key in ("mjd", "mag", "mag_err", "band")}
    h.update(np.asarray(lists["mjd"].value_lengths().to_numpy(zero_copy_only=False), dtype="<i8").tobytes())
    for key in ("mjd", "mag", "mag_err"):
        h.update(np.asarray(lists[key].flatten().to_numpy(zero_copy_only=False), dtype="<f8").tobytes())
    h.update("\n".join(lists["band"].flatten().to_pylist()).encode())
    return h.hexdigest()[:16]


def merge_bands(bands: dict[str, Band]) -> dict[str, Band]:
    """All bands as ONE series: each band minus its own weighted mean, then joined.

    A single-band method then uses every point of the row, as the model does.
    This assumes the same shape and amplitude in every band, which is close
    for the g and r bands of most variable stars. The name of the series is
    the band names joined with ``+``. A band with one point adds a zero.
    """
    if len(bands) <= 1:
        return dict(bands)
    ts, ys, es = [], [], []
    for t, y, e in bands.values():
        w = 1.0 / np.square(e)
        ts.append(t)
        ys.append(y - np.sum(w * y) / np.sum(w))
        es.append(e)
    t, y, e = np.concatenate(ts), np.concatenate(ys), np.concatenate(es)
    order = np.argsort(t, kind="stable")
    return {"+".join(bands): (t[order], y[order], e[order])}


def n_obs_key(label: str):
    """Sort key of the N labels: numbers first, in order; then "all"; the empty label last."""
    label = str(label)
    if label.isdigit():
        return (0, int(label), "")
    return (1, 0, label) if label else (2, 0, "")
