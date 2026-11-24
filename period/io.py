"""The candidates file: one parquet file with one row per (star, method).

This is THE format for candidate periods in this project. The baselines
write it (``period.run_baselines``) and ``period.score`` reads it. Our own
model will write the same file, so the same code scores it.

Columns (the first four are needed for scoring; the rest may be missing):

    gaia_id         string         the Gaia DR3 source id of the star
    method          string         the name of the method (any name)
    period_true     float64        the catalogue period in days
    periods         list<float64>  candidate periods in days, best first
    scores          list<float64>  the score of each candidate (same length)
    class_str       string         the fine class
    superclass_str  string         the class
    seconds         float64        seconds spent on this star by this method
    n_points        int64          points of the light curve that were used
    n_freq          int64          trial frequencies
    band            string         band(s) used, joined with "+"
    backend         string         the backend that ran
    grid_capped     bool           True when the frequency cap was hit
    error           string         the error text; empty when the method ran

Notes about the file (not per row) are kept in the parquet metadata under
the key ``period_meta`` as JSON (the command line, warm-up seconds, ...).

Only pyarrow and numpy are needed, so the main environment can write and
read these files too.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

REQUIRED = ("gaia_id", "method", "period_true", "periods")
META_KEY = b"period_meta"


def schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("gaia_id", pa.string()),
            ("method", pa.string()),
            ("period_true", pa.float64()),
            ("periods", pa.list_(pa.float64())),
            ("scores", pa.list_(pa.float64())),
            ("class_str", pa.string()),
            ("superclass_str", pa.string()),
            ("seconds", pa.float64()),
            ("n_points", pa.int64()),
            ("n_freq", pa.int64()),
            ("band", pa.string()),
            ("backend", pa.string()),
            ("grid_capped", pa.bool_()),
            ("error", pa.string()),
        ]
    )


_DEFAULTS = {
    "scores": None, "class_str": "", "superclass_str": "", "seconds": float("nan"),
    "n_points": 0, "n_freq": 0, "band": "", "backend": "", "grid_capped": False, "error": "",
}


def make_row(gaia_id, method, period_true, periods, **more) -> dict:
    """One row of the file. Columns that are not given get an empty value."""
    periods = [float(p) for p in np.asarray(periods, dtype=np.float64).ravel()]
    row = {"gaia_id": str(gaia_id), "method": str(method), "period_true": float(period_true),
           "periods": periods}
    for key, default in _DEFAULTS.items():
        row[key] = more.pop(key, default)
    if more:
        raise KeyError(f"unknown columns: {sorted(more)}")
    if row["scores"] is None:
        row["scores"] = [float("nan")] * len(periods)
    row["scores"] = [float(s) for s in np.asarray(row["scores"], dtype=np.float64).ravel()]
    if len(row["scores"]) != len(periods):
        raise ValueError("periods and scores must have the same length")
    return row


class CandidateWriter:
    """Write rows in pieces; the file gets its final name only when closed."""

    def __init__(self, path: str | Path, meta: dict | None = None):
        import pyarrow.parquet as pq

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.name + ".tmp")
        self.schema = schema()
        self.meta = dict(meta or {})
        self.writer = pq.ParquetWriter(str(self.tmp), self.schema)
        self.rows: list[dict] = []
        self.n_rows = 0

    def add(self, row: dict) -> None:
        self.rows.append(row)
        if len(self.rows) >= 2000:
            self.flush()

    def flush(self) -> None:
        import pyarrow as pa

        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.n_rows += len(self.rows)
            self.rows = []

    def close(self, meta: dict | None = None) -> None:
        """Finish the file. ``meta`` is added to the notes of the file."""
        self.flush()
        self.meta.update(meta or {})
        self.writer.add_key_value_metadata({META_KEY.decode(): json.dumps(self.meta)})
        self.writer.close()
        self.tmp.replace(self.path)


def write_candidates(path: str | Path, rows: Sequence[dict], meta: dict | None = None) -> None:
    """Write rows (from :func:`make_row`) to one parquet file."""
    writer = CandidateWriter(path, meta)
    for row in rows:
        writer.add(row)
    writer.close()


def read_meta(path: str | Path) -> dict:
    """The notes of one file (an empty dict when it has none)."""
    import pyarrow.parquet as pq

    meta = pq.read_metadata(str(path)).metadata or {}
    return json.loads(meta[META_KEY]) if META_KEY in meta else {}


def read_candidates(paths) -> dict:
    """Read one or more files into a dict of columns (plain lists and arrays).

    A column that a file does not have is filled with an empty value. The
    key ``file_meta`` holds the notes of each file.
    """
    import pyarrow.parquet as pq

    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: dict = {name: [] for name in schema().names}
    metas = []
    for path in paths:
        table = pq.read_table(str(path))
        missing = [c for c in REQUIRED if c not in table.column_names]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        n = table.num_rows
        for name in out:
            if name in table.column_names:
                out[name].extend(table.column(name).to_pylist())
            elif name == "scores":
                out[name].extend([float("nan")] * len(p) for p in table.column("periods").to_pylist())
            else:
                out[name].extend([_DEFAULTS[name]] * n)
        metas.append(read_meta(path))
    for name in ("periods", "scores"):
        out[name] = [[] if x is None else x for x in out[name]]
    for name in ("class_str", "superclass_str", "band", "backend", "error"):
        out[name] = ["" if x is None else x for x in out[name]]
    out["period_true"] = np.array(
        [np.nan if x is None else x for x in out["period_true"]], dtype=np.float64
    )
    out["seconds"] = np.array([np.nan if x is None else x for x in out["seconds"]], dtype=np.float64)
    out["file_meta"] = metas
    return out
