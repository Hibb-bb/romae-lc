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
    n_obs           string         the sparse test only: the N of the row ("16", ...,
                                   "all"); empty for a whole light curve

Notes about the file (not per row) are kept in the parquet metadata under
the key ``period_meta`` as JSON (the command line, warm-up seconds, ...).

A long run writes pieces first (:class:`PartWriter`): the folder
``<out>.parts/`` with numbered files, each a complete candidates file. When
the run ends the pieces are joined into ``<out>`` and the folder goes away.
If the run is killed, the pieces stay; they can be scored (give the folder
to ``period.score``) and the same command goes on after the last piece.

Only pyarrow and numpy are needed, so the main environment can write and
read these files too.
"""

from __future__ import annotations

import json
import shutil
import time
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
            ("n_obs", pa.string()),
        ]
    )


_DEFAULTS = {
    "scores": None, "class_str": "", "superclass_str": "", "seconds": float("nan"),
    "n_points": 0, "n_freq": 0, "band": "", "backend": "", "grid_capped": False, "error": "",
    "n_obs": "",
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
    """Write the rows of one file. The file gets its final name only when closed."""

    def __init__(self, path: str | Path, meta: dict | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta or {})
        self.rows: list[dict] = []

    def add(self, row: dict) -> None:
        self.rows.append(row)

    def close(self, meta: dict | None = None) -> None:
        """Write the file. ``meta`` is added to the notes of the file."""
        self.meta.update(meta or {})
        _write_file(self.path, self.rows, self.meta)


def _write_file(path: Path, rows, meta: dict) -> None:
    """One readable parquet file. It appears under its name only when complete."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(list(rows), schema=schema())
    table = table.replace_schema_metadata({META_KEY.decode(): json.dumps(meta)})
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, str(tmp))
    tmp.replace(path)


#: Notes that may differ between the pieces of one run.
_FREE_NOTES = ("command", "warmup_seconds", "part")


class PartWriter:
    """Write a long run in pieces, so that a run that is killed loses little.

    The rows of whole stars go to numbered piece files in the folder
    ``<out>.parts/`` (``part-00000.parquet``, ...). Every piece is a complete
    candidates file and can be read and scored at once. A new piece is
    written after ``part_stars`` stars or ``part_seconds`` seconds, whichever
    comes first. :meth:`close` joins the pieces into ``<out>`` and removes
    the folder.

    Start again with the same ``<out>`` and ``resume=True``: the pieces that
    are there are kept, and :attr:`stars_done` says how many stars (in the
    order of the run) they hold, so the run can skip them. The settings of
    the run (``meta`` without the command and the warm-up) must be the same
    as in the pieces; if not, a ValueError says so.
    """

    def __init__(self, path: str | Path, meta: dict | None = None, part_stars: int = 100,
                 part_seconds: float = 600.0, resume: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dir = parts_dir(self.path)
        self.meta = dict(meta or {})
        self.part_stars = max(1, int(part_stars))
        self.part_seconds = float(part_seconds)
        self.done = {"n_stars": 0, "n_rows": 0, "n_errors": 0, "n_capped": 0, "seconds": 0.0}
        self.worst_oversample = float("inf")
        if self.dir.is_dir() and not resume:
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for junk in self.dir.glob("*.tmp"):  # a piece that was being written when the run died
            junk.unlink()
        self.parts = sorted(self.dir.glob("part-*.parquet"))
        mine = self._settings(self.meta)
        for part in self.parts:
            old = read_meta(part)
            theirs = self._settings(old)
            if theirs != mine:
                diff = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
                raise ValueError(
                    f"{self.dir} holds pieces of a run with other settings ({', '.join(diff)}). "
                    f"Use another --out, or --fresh to throw the pieces away."
                )
            for key in self.done:
                self.done[key] += old["part"][key]
            self.worst_oversample = min(self.worst_oversample,
                                        old["part"]["worst_oversample"] or float("inf"))
        self.stars_done = int(self.done["n_stars"])  # stars that the pieces on disk hold
        self.rows: list[dict] = []
        self.pending = dict.fromkeys(self.done, 0)
        self.pending_worst = float("inf")
        self._clock()

    @staticmethod
    def _settings(meta: dict) -> dict:
        # through JSON, so that a tuple and a list compare equal
        return json.loads(json.dumps({k: v for k, v in meta.items() if k not in _FREE_NOTES}))

    def _clock(self) -> None:
        self.t_part = time.perf_counter()

    def add_star(self, rows: Sequence[dict], capped: bool = False,
                 oversample_eff: float = float("inf")) -> None:
        """Add all rows of one star. A piece is written when it is due."""
        self.rows.extend(rows)
        self.pending["n_stars"] += 1
        self.pending["n_rows"] += len(rows)
        self.pending["n_errors"] += sum(bool(r["error"]) for r in rows)
        self.pending["n_capped"] += bool(capped)
        if capped:
            self.pending_worst = min(self.pending_worst, float(oversample_eff))
        if (self.pending["n_stars"] >= self.part_stars
                or time.perf_counter() - self.t_part >= self.part_seconds):
            self.checkpoint()

    def checkpoint(self) -> None:
        """Write the stars added so far as one more piece."""
        if not self.pending["n_stars"]:
            return
        self.pending["seconds"] = time.perf_counter() - self.t_part
        part = self.dir / f"part-{len(self.parts):05d}.parquet"
        worst = self.pending_worst if self.pending_worst < float("inf") else None
        note = {**self.pending, "worst_oversample": worst}
        _write_file(part, self.rows, {**self.meta, "part": note})
        self.parts.append(part)
        for key in self.done:
            self.done[key] += self.pending[key]
        self.worst_oversample = min(self.worst_oversample, self.pending_worst)
        self.rows = []
        self.pending = dict.fromkeys(self.done, 0)
        self.pending_worst = float("inf")
        self._clock()

    def close(self, meta: dict | None = None) -> None:
        """Write the last piece, join all pieces into the one file, remove the folder."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.checkpoint()
        tables = [_read_part(p) for p in self.parts]
        table = pa.concat_tables(tables) if tables else schema().empty_table()
        total = {"n_stars": self.done["n_stars"], "n_capped": self.done["n_capped"],
                 "total_seconds": self.done["seconds"], "n_parts": len(self.parts)}
        _write_file(self.path, table, {**self.meta, **total, **(meta or {})})
        shutil.rmtree(self.dir)


def _read_part(path):
    """One piece with the columns of today's schema. A piece written before a
    column was added gets the empty value of that column."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(str(path))
    for f in schema():
        if f.name not in table.column_names:
            table = table.append_column(f, pa.array([_DEFAULTS[f.name]] * table.num_rows, f.type))
    return table.select(schema().names).cast(schema())


def parts_dir(path: str | Path) -> Path:
    """The folder of the pieces of the candidates file ``path``."""
    path = Path(path)
    return path.with_name(path.name + ".parts")


def expand_paths(paths) -> list[Path]:
    """Files as given; a folder (for example ``<out>.parts``) gives its parquet files."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: list[Path] = []
    for path in map(Path, paths):
        if path.is_dir():
            found = sorted(path.glob("*.parquet"))
            if not found:
                raise FileNotFoundError(f"no parquet file in the folder {path}")
            out.extend(found)
        else:
            out.append(path)
    return out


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
    key ``file_meta`` holds the notes of each file. A folder stands for the
    parquet files in it, so the pieces of a run that was killed
    (``<out>.parts``) are read like one file.
    """
    import pyarrow.parquet as pq

    paths = expand_paths(paths)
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
    for name in ("class_str", "superclass_str", "band", "backend", "error", "n_obs"):
        out[name] = ["" if x is None else x for x in out[name]]
    out["period_true"] = np.array(
        [np.nan if x is None else x for x in out["period_true"]], dtype=np.float64
    )
    out["seconds"] = np.array([np.nan if x is None else x for x in out["seconds"]], dtype=np.float64)
    out["file_meta"] = metas
    return out
