"""Read stars from the PC_matches arrow files, one star at a time.

The data is a Hugging Face ``DatasetDict`` saved to disk: one folder per split
with ``data-*.arrow`` files in the Arrow IPC stream format. This module reads
them with pyarrow only (no ``datasets``, no torch), one record batch at a
time, so the memory use stays small.

The cleaning is the same as in ``src/data.py`` (``load_pc``):
  * a point with ``clean == False`` or ``quality_flag != 0`` is dropped,
  * a point with a non-finite time or magnitude is dropped,
  * an error that is not finite or not positive is replaced by the median
    error of the star (1.0 when the star has no valid error),
  * a star without a positive catalogue period is skipped.

Values stay in magnitudes and times stay in MJD (days). Points are sorted by
time inside each band.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SURVEYS = ("ZTF", "ATLAS", "ASASSN")

#: One band of a star: (mjd, mag, err), three float64 arrays of the same length.
Band = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass
class Star:
    """One star: its labels and its cleaned light curve per band."""

    gaia_id: str
    period: float  # the catalogue period in days
    class_str: str
    superclass_str: str
    bands: dict[str, Band] = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        """Number of points over all bands."""
        return int(sum(b[0].size for b in self.bands.values()))

    @property
    def baseline(self) -> float:
        """Days between the first and the last point over all bands."""
        return baseline_of(self.bands)


def baseline_of(bands: dict[str, Band]) -> float:
    """Days between the first and the last point over all bands (0 if empty)."""
    lo, hi = np.inf, -np.inf
    for t, _, _ in bands.values():
        if t.size:
            lo, hi = min(lo, float(t.min())), max(hi, float(t.max()))
    return hi - lo if hi > lo else 0.0


def survey_of(band: str) -> str:
    """The survey of a band name: the part after the last underscore."""
    return band.rsplit("_", 1)[-1]


def split_files(root: str | Path, split: str) -> list[Path]:
    """The arrow files of one split, in the order ``datasets`` reads them."""
    folder = Path(root) / split
    if not folder.is_dir():
        raise FileNotFoundError(f"no split folder {folder}")
    state = folder / "state.json"
    if state.is_file():
        names = [d["filename"] for d in json.loads(state.read_text()).get("_data_files", [])]
        files = [folder / n for n in names]
        if files and all(f.is_file() for f in files):
            return files
    files = sorted(folder.glob("data-*.arrow")) or sorted(folder.glob("*.arrow"))
    if not files:
        raise FileNotFoundError(f"no arrow files in {folder}")
    return files


def count_rows(root: str | Path, split: str = "test") -> int:
    """The number of rows of one split (an upper limit for the number of stars).

    It reads only the batch headers of the memory-mapped files, so it is fast.
    """
    import pyarrow as pa
    import pyarrow.ipc as ipc

    n = 0
    for path in split_files(root, split):
        with pa.memory_map(str(path), "r") as source:
            for batch in ipc.open_stream(source):
                n += batch.num_rows
    return n


def _list_parts(lists, dtype, fill):
    """A list column as (offsets, flat values, row-is-valid).

    ``values[offsets[i]:offsets[i + 1]]`` is the list of row ``i``. A null
    inside a list becomes ``fill``.
    """
    import pyarrow.compute as pc

    values = lists.values
    if values.null_count:
        values = pc.fill_null(values, fill)
    flat = np.asarray(values.to_numpy(zero_copy_only=False), dtype=dtype)
    offsets = np.asarray(lists.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    valid = np.asarray(lists.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
    return offsets, flat, valid


def _band_columns(band) -> dict:
    """The numpy views of one band struct column of a record batch."""
    names = [f.name for f in band.type]
    out = {"valid": np.asarray(band.is_valid().to_numpy(zero_copy_only=False), dtype=bool)}
    out["mjd"] = _list_parts(band.field("mjd"), np.float64, np.nan)
    out["mag"] = _list_parts(band.field("mag"), np.float64, np.nan)
    out["err"] = _list_parts(band.field("mag_unc"), np.float64, np.nan)
    if "clean" in names:
        out["clean"] = _list_parts(band.field("clean"), bool, True)
    if "quality_flag" in names:
        out["quality"] = _list_parts(band.field("quality_flag"), np.int64, 0)
    return out


def _row_list(parts, i):
    """The list of row ``i`` of a column from :func:`_list_parts` (empty if null)."""
    offsets, flat, valid = parts
    if not valid[i]:
        return flat[:0]
    return flat[offsets[i] : offsets[i + 1]]


def _clean_band(cols: dict, i: int) -> Band | None:
    """The cleaned (mjd, mag, err) of row ``i`` of one band, or None if empty."""
    if not cols["valid"][i]:
        return None
    t = _row_list(cols["mjd"], i)
    y = _row_list(cols["mag"], i)
    e = _row_list(cols["err"], i)
    n = min(t.size, y.size)
    if n == 0:
        return None
    t, y = t[:n], y[:n]
    e = e[:n] if e.size >= n else np.full(n, np.nan)
    keep = np.isfinite(t) & np.isfinite(y)
    if "clean" in cols:
        c = _row_list(cols["clean"], i)
        if c.size >= n:
            keep &= c[:n]
    if "quality" in cols:
        q = _row_list(cols["quality"], i)
        if q.size >= n:
            keep &= q[:n] == 0
    if not keep.any():
        return None
    t, y, e = t[keep], y[keep], e[keep]
    e = np.where(np.isfinite(e) & (e > 0), e, np.nan)
    order = np.argsort(t, kind="stable")
    return t[order].copy(), y[order].copy(), e[order].copy()


def _fill_errors(bands: dict[str, Band]) -> dict[str, Band]:
    """Replace missing errors by the median error of the star (1.0 if none)."""
    errs = [e for _, _, e in bands.values()]
    if not any(np.isnan(e).any() for e in errs):
        return bands
    good = np.concatenate(errs)
    good = good[np.isfinite(good)]
    fill = float(np.median(good)) if good.size else 1.0
    return {b: (t, y, np.where(np.isfinite(e), e, fill)) for b, (t, y, e) in bands.items()}


def iter_stars(
    root: str | Path,
    split: str = "test",
    surveys: Sequence[str] | None = None,
    max_stars: int | None = None,
    need_period: bool = True,
) -> Iterator[Star]:
    """Yield the stars of one split, one at a time.

    Args:
        root: The dataset folder (it holds ``train``, ``validation``, ``test``).
        split: The split name.
        surveys: Keep only the bands of these surveys (``"ZTF"``, ``"ATLAS"``,
            ``"ASASSN"``). None keeps every band.
        max_stars: Stop after this many stars were yielded.
        need_period: Skip a star without a positive catalogue period.

    A star with no point left in the chosen bands is skipped. So the same
    ``surveys`` and ``max_stars`` always give the same stars in the same order.
    """
    import pyarrow as pa
    import pyarrow.ipc as ipc

    if surveys is not None:
        surveys = tuple(surveys)
        if not surveys:
            raise ValueError("surveys is empty; give None for every band")
    n_out = 0
    for path in split_files(root, split):
        with pa.memory_map(str(path), "r") as source:
            reader = ipc.open_stream(source)
            for batch in reader:
                names = batch.schema.names
                lc = batch.column(names.index("lightcurve"))
                band_names = [f.name for f in lc.type]
                if surveys is not None:
                    band_names = [b for b in band_names if survey_of(b) in surveys]
                cols = {b: _band_columns(lc.field(b)) for b in band_names}
                lc_valid = np.asarray(lc.is_valid().to_numpy(zero_copy_only=False), dtype=bool)

                def col(name, default=None):
                    if name not in names:
                        return [default] * batch.num_rows
                    return batch.column(names.index(name)).to_pylist()

                ids = col("gaia_dr3_source_id")
                periods = col("period")
                classes = col("class_str", "")
                supers = col("superclass_str", "")
                for i in range(batch.num_rows):
                    p = periods[i]
                    p = float("nan") if p is None else float(p)
                    if need_period and not p > 0:
                        continue
                    if not lc_valid[i]:
                        continue
                    bands = {}
                    for b in band_names:
                        got = _clean_band(cols[b], i)
                        if got is not None:
                            bands[b] = got
                    if not bands:
                        continue
                    yield Star(
                        gaia_id="" if ids[i] is None else str(ids[i]),
                        period=p,
                        class_str=classes[i] or "",
                        superclass_str=supers[i] or "",
                        bands=_fill_errors(bands),
                    )
                    n_out += 1
                    if max_stars is not None and n_out >= max_stars:
                        return
