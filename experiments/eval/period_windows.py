"""The sparse period test, model side: the same few points for the model and for the classical tools.

Question: does the spectral layer still find the period when a window has few observations?

Two steps.

1. The POINTS file. For every star of a split, ONE window is picked: the window of the evaluation grid
   (length ``--window`` days, starts ``--stride`` windows apart) that holds the most points; on a tie the
   earliest. The choice needs no checkpoint, so every checkpoint and every classical tool gets the same
   window. For each N of ``--ns``, N points of the window are drawn at random without replacement. The
   draws are nested: the points of a smaller N are a subset of the points of a larger N (one seeded
   shuffle per star, N = its first N entries). ``all`` is the window as the model would see it: every
   point, or ``--cap`` of them when it has more. A star whose window has fewer than N points has no row
   for that N. The file has one row per (star, N) with the points in RAW units: MJD in days, magnitudes
   and magnitude errors as in the dataset, band names. The classical tools need nothing else
   (``python -m period.run_points``).

2. The CANDIDATES files, one per checkpoint, in the format of ``period/`` (``period/README.md``), method
   name ``model:<run>``. The encoder runs on exactly the points of the file (the file is read back, the
   light curves are not used again). Per row: the top ``--k`` distinct peaks of the spectral layer's
   logits, best first, each refined to sub-bin like ``spectral_frequency(mode="local")``; the logit of
   each peak (``scores``) and its softmax probability (``probs``); the seconds per star; and two
   confidence numbers for a later false-alarm test (``conf_max_prob``, ``conf_entropy``).

Distinct peaks. Two candidates of one row are at least ``max(--min-sep x f, --min-rayleigh / baseline)``
apart in frequency; the baseline is the time from the first to the last point of the row. The second
term is the floor of the classical peak picker (``period/peaks.py``: 3 / baseline, about 0.012 cycles
per day for a 250-day window). Without it the model could give ten candidates within a few per cent of
one long period, where a classical tool has room for one: "the first k candidates" would not mean the
same on the two sides. The relative term (0.5 %) is wider than the classical one (0.1 %), so the model's
rule is never the looser one. ``--min-rayleigh 0`` switches the floor off (the rule before this was added).

Every candidates file carries ``points_id`` in its notes: a hash of the points it was made from.
``period.score --points FILE`` works out the same hash from the points file and stops when they differ.

Normalisation (``--norm``). The encoder was trained on light curves standardised per band with the median
and the scatter of the WHOLE light curve. Here the model may only use the chosen points, so the statistics
come from them:

- ``points`` (default): ``src.normalize`` on the chosen points, per band. A band with one point, or with
  no spread, is centred and keeps a unit scale (the rule of ``normalize``). With N = 16 over two or three
  bands the scale of a band comes from about five points and is noisy. This is part of the test.
- ``pooled``: the median per band, and ONE scale for all bands (the scatter of all centred values
  together). Steadier with few points per band, but not what the encoder saw in training when the bands
  have different amplitudes. The method name gets the ending ``:pooled``.

A row with fewer tokens than the checkpoint's training minimum (``min_tokens``, 16) is still run and has
``below_min_tokens = True``.

Seconds: the wall time of one batch (the encoder forward and the peak picking; with CUDA the clock waits
for the GPU), divided by the rows of the batch. The first batch is run once before the clock starts.
Making tokens is not counted. Rows are batched by their number of points, so a batch has little padding.

    python -m experiments.eval.period_windows --ckpts experiments/runs/enc_o3_ph/mae.pt --surveys ZTF
    python -m experiments.eval.period_windows --ckpts experiments/runs/enc_le2/mae.pt \\
        --points experiments/results/period_windows/points_test_ZTF.parquet        # the same points again

A points file that is there is read, not made again. Under the default name it must have been made with
the same settings (data root, split, surveys, window, stride, N list, cap, seed, star limit); if not, the
command stops. A file named with ``--points`` is used as it is, with a NOTE; ``--strict-points`` makes
the command stop there too. The job script always sets ``--strict-points``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from experiments.checkpoint import load_encoder
from experiments.data import norm_kwargs, survey_list
from experiments.eval.common_eval import run_name, spectral_layers
from experiments.utils import add_device_arg, get_device
from src import PC_BANDS, FrameConfig, Record, load_pc, normalize

from experiments.windows import grid_starts

META_KEY = "period_meta"  # the same key as period/io.py
DEFAULT_NS = ("16", "24", "32", "48", "64", "96", "128", "all")
OUT_DIR = "experiments/results/period_windows"
#: The relative distance between two peaks in ``period/peaks.py`` (MIN_REL). Keep the two alike.
CLASSICAL_MIN_REL = 1e-3
#: The settings that fix the points. A points file made with other values is not reused.
POINT_KEYS = ("data", "split", "surveys", "window", "stride", "ns", "cap", "seed", "max_stars", "min_points")


# ------------------------------------------------------------------ step 1: the points


def pick_window(t: np.ndarray, window: float, stride: float) -> tuple[float, np.ndarray]:
    """The grid window with the most points (the earliest on a tie). Returns ``(start, mask)``; times in
    days, any order. The grid is the evaluation grid of ``experiments.windows.grid_starts``."""
    rec = Record(np.asarray(t), None, None, None, 0, float("nan"))
    starts = grid_starts(rec, FrameConfig(n_frames=1, window=float(window)), advance=float(stride))
    ts = np.sort(np.asarray(t, dtype=np.float64))
    counts = np.searchsorted(ts, starts + window, "left") - np.searchsorted(ts, starts, "left")
    start = float(starts[int(np.argmax(counts))])  # argmax gives the first of equal counts
    t64 = np.asarray(t, dtype=np.float64)
    return start, (t64 >= start) & (t64 < start + window)


def star_seed(seed: int, gaia_id) -> list[int]:
    """The seed of one star: from its id, so it does not depend on the order or the number of stars."""
    return [int(seed), zlib.crc32(str(gaia_id).encode())]


def nested_subsets(n: int, ns, cap: int, seed) -> dict[str, np.ndarray]:
    """``{N label: sorted indices into the n window points}``. One shuffle; N = its first N entries, so the
    subsets are nested. ``all`` = the first ``min(n, cap)`` entries. An N above ``n`` gets no entry."""
    perm = np.random.default_rng(seed).permutation(n)
    out = {}
    for label in ns:
        if label == "all":
            out[label] = np.sort(perm[: min(n, cap)])
        elif int(label) <= n:
            out[label] = np.sort(perm[: int(label)])
    return out


def star_rows(rec: Record, window: float, stride: float, ns, cap: int, seed: int) -> list[dict]:
    """The rows of one star (raw record from ``load_pc``: ``y = -mag``, times from the first point)."""
    gid = rec.meta.get("id")
    start, mask = pick_window(rec.t, window, stride)
    idx = np.flatnonzero(mask)
    idx = idx[np.lexsort((rec.band[idx], rec.t[idx]))]  # by time, then band: a fixed order before the shuffle
    t0 = float(rec.meta.get("t0", 0.0))
    rows = []
    for label, sub in nested_subsets(len(idx), ns, cap, star_seed(seed, gid)).items():
        i = idx[sub]
        bands = [PC_BANDS[b] for b in rec.band[i]]
        rows.append(dict(
            gaia_id="" if gid is None else str(gid),
            class_str=str(rec.meta.get("class_str", "")),
            superclass_str=str(rec.meta.get("superclass_str", "")),
            period_true=float(rec.period),
            survey="+".join(sorted({b.rsplit("_", 1)[-1] for b in bands})),
            n_obs=str(label),
            n_points=int(len(i)),
            n_window=int(len(idx)),
            window_start=start + t0,
            window=float(window),
            mjd=(rec.t[i].astype(np.float64) + t0).tolist(),
            mag=(-rec.y[i].astype(np.float64)).tolist(),
            mag_err=rec.err[i].astype(np.float64).tolist(),
            band=bands,
        ))
    return rows


def points_schema():
    import pyarrow as pa

    f64 = pa.list_(pa.float64())
    return pa.schema([
        ("gaia_id", pa.string()), ("class_str", pa.string()), ("superclass_str", pa.string()),
        ("period_true", pa.float64()), ("survey", pa.string()), ("n_obs", pa.string()),
        ("n_points", pa.int64()), ("n_window", pa.int64()), ("window_start", pa.float64()),
        ("window", pa.float64()), ("mjd", f64), ("mag", f64), ("mag_err", f64), ("band", pa.list_(pa.string())),
    ])  # fmt: skip


def write_parquet(path, rows: list[dict], schema, meta: dict) -> None:
    """One parquet file with the notes ``meta`` (JSON under ``period_meta``). It gets its name when complete."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema).replace_schema_metadata({META_KEY: json.dumps(meta)})
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, str(tmp))
    tmp.replace(path)


def read_parquet(path) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(str(path))
    meta = table.schema.metadata or {}
    return table.to_pylist(), json.loads(meta[META_KEY.encode()]) if META_KEY.encode() in meta else {}


def points_id(rows: list[dict]) -> str:
    """A hash of the points of all rows: the stars, the N labels and every time, magnitude, error and band,
    in file order. ``period.points.points_id`` works out the same value from the file (keep the two alike).
    A candidates file carries it, so the scoring can tell which points the file was made from."""
    h = hashlib.sha1()
    for key in ("gaia_id", "n_obs"):
        h.update("\n".join(str(r[key]) for r in rows).encode() + b"\0")
    h.update(np.array([len(r["mjd"]) for r in rows], dtype="<i8").tobytes())
    for key in ("mjd", "mag", "mag_err"):
        h.update(np.array([x for r in rows for x in r[key]], dtype="<f8").tobytes())
    h.update("\n".join(b for r in rows for b in r["band"]).encode())
    return h.hexdigest()[:16]


def build_points(data: str, split: str, surveys, window: float, stride: float, ns, cap: int, seed: int,
                 max_stars: int | None, min_points: int) -> list[dict]:  # fmt: skip
    """The rows of the points file for one split of one data root."""
    recs = load_pc(data, split, label_field="class_str", max_rows=max_stars, min_points=min_points, surveys=surveys)
    rows = []
    for rec in recs:
        rows.extend(star_rows(rec, window, stride, ns, cap, seed))
    return rows


# ------------------------------------------------------------------ step 2: the model on the points


def pooled_normalize(rec: Record, eps: float = 1e-6) -> Record:
    """Median per band, one scale for all bands: 1.4826 x MAD of all centred values (then the standard
    deviation, then 1, as ``src.normalize`` falls back)."""
    y = rec.y.astype(np.float32).copy()
    for b in np.unique(rec.band):
        g = rec.band == b
        y[g] -= np.median(y[g])
    scale = 1.4826 * float(np.median(np.abs(y - np.median(y))))
    if scale <= eps:
        scale = float(y.std())
    if scale <= eps:
        scale = 1.0
    return Record(rec.t, y / scale, rec.err.astype(np.float32) / scale, rec.band, rec.label, rec.period, rec.meta)


def frame_of(row: dict, norm: str = "points", norm_kw=None) -> tuple:
    """One row of the points file as the ``(t, y, band, err)`` window the tokenizer takes: times from the
    window start, ``y = -mag`` standardised with the statistics of these points only."""
    t = (np.asarray(row["mjd"], dtype=np.float64) - float(row["window_start"])).astype(np.float32)
    y = (-np.asarray(row["mag"], dtype=np.float64)).astype(np.float32)
    err = np.asarray(row["mag_err"], dtype=np.float64).astype(np.float32)
    band = np.array([PC_BANDS.index(b) for b in row["band"]], dtype=np.int64)
    rec = Record(t, y, err, band, 0, float(row["period_true"]))
    if norm == "points":
        rec = normalize(rec, **(norm_kw or {}))
    elif norm == "pooled":
        rec = pooled_normalize(rec)
    else:
        raise ValueError(f"--norm must be points or pooled, got {norm!r}")
    return rec.t, rec.y, rec.band, rec.err


def row_baseline(row: dict) -> float:
    """Days from the first to the last point of a row (what ``period/`` uses for its grid and its peaks)."""
    return float(max(row["mjd"]) - min(row["mjd"])) if len(row["mjd"]) else 0.0


def top_peaks(logits: torch.Tensor, layer, k: int = 10, min_sep: float = 0.005, local: int = 5,
              baseline=None, min_rayleigh: float = 3.0):  # fmt: skip
    """The ``k`` best distinct peaks of the logits ``[B, K]``, best first.

    A peak is a local maximum. Peaks are taken from the highest down; a new peak must be far enough from
    every peak already taken. Far enough means both: ``min_sep`` as a relative distance in frequency
    (0.005 = 10 bins of the default grid), and ``min_rayleigh / baseline`` cycles per day, the floor of the
    classical picker (``period/peaks.py``). ``baseline``: days per row ``[B]``, or one number; None or 0 =
    no floor. The floor is the wider term for periods above about ``baseline x min_sep / min_rayleigh``
    (0.4 d for 250 days). With a floor, the rule of the classical picker is then checked once more on the
    refined frequencies (``max(0.001 x f, floor)``), because refining can move two peaks towards each
    other: a peak that fails is dropped and the next one moves up. For this, ``2 k`` peaks are picked
    first. Each peak is refined like ``spectral_frequency(mode="local")``: the softmax centroid
    of the logits within ``local`` bins of the peak. The first peak is the argmax, so its period is the one
    ``mode="local"`` gives.

    Returns ``(periods [B, k] float64 days, logit [B, k], prob [B, k], mass [B, k])``; NaN where a row has
    fewer peaks. ``prob`` is the softmax probability of the peak bin (softmax over all bins), ``mass`` the
    probability within ``local`` bins of it.
    """
    lg = logits.detach().float()
    n_rows, n_bins = lg.shape
    prob = torch.softmax(lg, -1)
    ninf = lg.new_full((n_rows, 1), float("-inf"))
    is_max = (lg > torch.cat([ninf, lg[:, :-1]], 1)) & (lg >= torch.cat([lg[:, 1:], ninf], 1))
    is_max[:, 0] = lg[:, 0] > lg[:, 1]  # an end of the grid counts only when it is higher than its neighbour
    is_max.scatter_(1, lg.argmax(-1, keepdim=True), True)
    work = torch.where(is_max, lg, lg.new_tensor(float("-inf")))
    sep = max(1, int(math.ceil(math.log1p(min_sep) / layer.step - 1e-9)))
    bins = torch.arange(n_bins, device=lg.device)
    freq = torch.exp(layer.log_f0 + layer.step * bins.double())  # cycles per day at each bin
    floor = torch.zeros(n_rows, dtype=torch.float64, device=lg.device)
    if baseline is not None and min_rayleigh > 0:
        base = torch.as_tensor(baseline, dtype=torch.float64, device=lg.device).expand(n_rows)
        floor = torch.where(base > 0, min_rayleigh / base.clamp_min(1e-12), floor)
    recheck = bool((floor > 0).any())
    k_out, k = k, (2 * k if recheck else k)  # spare peaks for the ones the second check drops
    picked, found = [], []
    for _ in range(k):
        v, am = work.max(-1)
        picked.append(am)
        found.append(torch.isfinite(v))
        near = (bins[None] - am[:, None]).abs() < sep
        near |= (freq[None] - freq[am][:, None]).abs() < floor[:, None]
        work = work.masked_fill(near, float("-inf"))
    am, ok = torch.stack(picked, 1), torch.stack(found, 1)  # [B, k]
    offs = torch.arange(-local, local + 1, device=lg.device)
    pos = (am[..., None] + offs).clamp(0, n_bins - 1)  # [B, k, 2 local + 1]
    near = lg[:, None, :].expand(-1, k, -1).gather(2, pos)
    coord = (torch.softmax(near, -1) * pos.float()).sum(-1)
    period = 1.0 / torch.exp(layer.log_f0 + layer.step * coord.double())
    raw = am[..., None] + offs
    inside = (raw >= 0) & (raw < n_bins)  # a bin past the edge of the grid is not counted twice
    peak_mass = (prob[:, None, :].expand(-1, k, -1).gather(2, pos) * inside).sum(-1)
    out = [period, lg.gather(1, am).double(), prob.gather(1, am).double(), peak_mass.double()]
    if recheck:  # the classical rule on the refined frequencies, best first
        f = 1.0 / period
        keep = torch.zeros_like(ok)
        for j in range(k):
            need = torch.maximum(CLASSICAL_MIN_REL * torch.maximum(f[:, j : j + 1], f[:, :j]), floor[:, None])
            far = ((f[:, j : j + 1] - f[:, :j]).abs() >= need) | ~keep[:, :j]
            keep[:, j] = ok[:, j] & far.all(1)
        order = torch.argsort((~keep).int(), dim=1, stable=True)[:, :k_out]  # the kept peaks first, in their order
        ok = keep.gather(1, order)
        out = [x.gather(1, order) for x in out]
    nan = float("nan")
    return tuple(x.masked_fill(~ok, nan) for x in out)


def candidates_schema():
    """The columns of ``period/io.py`` (same names and types), then the extra columns of the model."""
    import pyarrow as pa

    f64 = pa.list_(pa.float64())
    return pa.schema([
        ("gaia_id", pa.string()), ("method", pa.string()), ("period_true", pa.float64()), ("periods", f64),
        ("scores", f64), ("class_str", pa.string()), ("superclass_str", pa.string()), ("seconds", pa.float64()),
        ("n_points", pa.int64()), ("n_freq", pa.int64()), ("band", pa.string()), ("backend", pa.string()),
        ("grid_capped", pa.bool_()), ("error", pa.string()), ("n_obs", pa.string()),
        # extra: read by nothing in period/ yet
        ("probs", f64), ("peak_mass", f64), ("conf_max_prob", pa.float64()), ("conf_entropy", pa.float64()),
        ("below_min_tokens", pa.bool_()), ("window_start", pa.float64()), ("survey", pa.string()),
    ])  # fmt: skip


def _sync(dev) -> None:
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def model_candidates(ckpt, rows: list[dict], k: int = 10, min_sep: float = 0.005, norm: str = "points",
                     batch_size: int = 64, dev="cpu", method: str | None = None, keep_tokens: list | None = None,
                     min_rayleigh: float = 3.0):  # fmt: skip
    """Run the encoder of ``ckpt`` on the rows of a points file. Returns ``(candidate rows, notes)``.

    ``keep_tokens``: a list that gets ``(row index, values, positions)`` of every row as the encoder saw it
    (for the tests)."""
    enc, meta = load_encoder(ckpt, dev)
    spec, cfg = meta.spec, meta.cfg
    layers = spectral_layers(enc)
    if not layers:
        raise ValueError(f"{ckpt} has no spectral layer")
    method = method or ("model:" + run_name(ckpt) + ("" if norm == "points" else ":" + norm))
    order = sorted(range(len(rows)), key=lambda i: rows[i]["n_points"])
    out: list[dict | None] = [None] * len(rows)
    first = True
    for lo in range(0, len(order), batch_size):
        ids = order[lo : lo + batch_size]
        tokens = spec.tokens([frame_of(rows[i], norm, norm_kwargs(meta.args)) for i in ids]).to(dev)
        base = torch.tensor([row_baseline(rows[i]) for i in ids], dtype=torch.float64, device=dev)
        if keep_tokens is not None:
            for j, i in enumerate(ids):
                real = ~tokens.pad_mask[j]
                keep_tokens.append((i, tokens.values[j][real].cpu(), tokens.positions[j][:, real].cpu()))
        for attempt in (0, 1) if first else (1,):  # the first batch runs once before the clock starts
            for m in layers:
                m.last_logits = None
            _sync(dev)
            t0 = time.perf_counter()
            enc.encode([tokens])
            layer = spectral_layers(enc, ran=True)[0]
            logits = layer.last_logits.float()
            periods, logit, prob, mass = (x.cpu().numpy() for x in top_peaks(logits, layer, k, min_sep, baseline=base, min_rayleigh=min_rayleigh))
            _sync(dev)
            seconds = (time.perf_counter() - t0) / len(ids)
        first = False
        p_all = torch.softmax(logits, -1)
        entropy = (-(p_all * torch.log(p_all + 1e-9)).sum(-1) / math.log(layer.n_bins)).cpu().numpy()
        for j, i in enumerate(ids):
            row, good = rows[i], np.isfinite(periods[j])
            out[i] = dict(
                gaia_id=row["gaia_id"], method=method, period_true=row["period_true"],
                periods=periods[j][good].tolist(), scores=logit[j][good].tolist(),
                class_str=row["class_str"], superclass_str=row["superclass_str"], seconds=float(seconds),
                n_points=int(row["n_points"]), n_freq=int(layer.n_bins), band="+".join(dict.fromkeys(row["band"])),
                backend=str(torch.device(dev).type), grid_capped=False, error="", n_obs=row["n_obs"],
                probs=prob[j][good].tolist(), peak_mass=mass[j][good].tolist(), conf_max_prob=float(prob[j][0]),
                conf_entropy=float(entropy[j]), below_min_tokens=bool(row["n_points"] < cfg.min_tokens),
                window_start=row["window_start"], survey=row["survey"],
            )  # fmt: skip
    notes = dict(ckpt=str(ckpt), method=method, step=meta.step, norm=norm, k=k, min_sep=min_sep,
                 min_rayleigh=min_rayleigh, points_id=points_id(rows), p_min=layer.p_min,
                 p_max=layer.p_max, n_bins=layer.n_bins, min_tokens=cfg.min_tokens, max_tokens=cfg.max_tokens,
                 ckpt_window=cfg.window, device=str(dev), refine=True)  # fmt: skip
    return out, notes


# ------------------------------------------------------------------ the command


def survey_tag(surveys) -> str:
    return "-".join(surveys) if surveys else "all"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpts", nargs="*", default=[], help="checkpoints (mae.pt); none = only the points file")
    p.add_argument("--data", default=None, help="data root; default = the first checkpoint's")
    p.add_argument("--surveys", nargs="+", default=None, help="keep only the bands of these surveys (ZTF, ATLAS, ASASSN); 'all' = every band; default: the first checkpoint's")
    p.add_argument("--split", default="test")
    p.add_argument("--max-stars", type=int, default=None, help="use only the first rows of the split")
    p.add_argument("--min-points", type=int, default=8, help="drop stars with fewer points (as the data loader does)")
    p.add_argument("--window", type=float, default=250.0, help="window length, days (not taken from the checkpoint)")
    p.add_argument("--stride", type=float, default=0.25, help="spacing of the window starts, in windows")
    p.add_argument("--ns", nargs="+", default=list(DEFAULT_NS), help="numbers of points; 'all' = the window, capped")
    p.add_argument("--cap", type=int, default=256, help="most points of 'all' (the max_tokens of the checkpoints)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=10, help="candidates per row")
    p.add_argument("--min-sep", type=float, default=0.005, help="smallest relative distance in frequency between two peaks")
    p.add_argument("--min-rayleigh", type=float, default=3.0, help="also at least this many times 1 / baseline apart, in cycles per day (the floor of the classical peak picker); 0 = no floor")
    p.add_argument("--norm", default="points", choices=("points", "pooled"), help="see the text at the top of this file")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--points", default=None, help="the points file; default <out-dir>/points_<split>_<surveys>.parquet. A file that is there is read, not made again")
    p.add_argument("--fresh", action="store_true", help="make the points file again")
    p.add_argument("--strict-points", action="store_true", help="with --points: stop when the file was made with other settings (the job script sets this)")
    add_device_arg(p)
    a = p.parse_args(argv)
    for n in a.ns:
        if n != "all" and not (n.isdigit() and int(n) > 0):
            p.error(f"--ns takes positive numbers and 'all', got {n!r}")
    dev = get_device(a)

    data, surveys = a.data, a.surveys
    if (data is None or surveys is None) and a.ckpts:
        saved = load_encoder(a.ckpts[0], "cpu")[1].args
        data = data or saved.get("data")
        surveys = surveys if surveys is not None else saved.get("surveys")
    surveys = survey_list(surveys)
    out_dir = Path(a.out_dir)
    points_path = Path(a.points) if a.points else None
    if points_path is None:
        if data is None:
            p.error("give --data, or --ckpts, or --points")
        points_path = out_dir / f"points_{a.split}_{survey_tag(surveys)}.parquet"
    want = dict(data=None if data is None else str(data), split=a.split, surveys=None if surveys is None else list(surveys),
                window=a.window, stride=a.stride, ns=list(a.ns), cap=a.cap, seed=a.seed, max_stars=a.max_stars,
                min_points=a.min_points)  # fmt: skip

    if points_path.is_file() and not a.fresh:
        rows, meta = read_parquet(points_path)
        diff = [k for k in POINT_KEYS if json.loads(json.dumps(want[k])) != meta.get(k)]
        what = "; ".join(f"{k}: the file has {meta.get(k)!r}, this command asks for {want[k]!r}" for k in diff)
        if diff and (not a.points or a.strict_points):  # a default name, or --strict-points: the settings must be the same
            p.error(f"{points_path} was made with other settings ({what}). Use --fresh to make it again, or --points with another name.")
        if diff:  # a file named by hand is taken as it is
            print(f"NOTE: {points_path} was made with other settings than this command asks for ({what}). The file is used as it is; --fresh makes it again, --strict-points stops here.", flush=True)
        print(f"points   read {points_path}: {len(rows)} rows, {len({r['gaia_id'] for r in rows})} stars", flush=True)
    else:
        if data is None:
            p.error("no data root: give --data or --ckpts")
        t0 = time.time()
        rows = build_points(data, a.split, surveys, a.window, a.stride, a.ns, a.cap, a.seed, a.max_stars, a.min_points)
        meta = dict(want, command=" ".join(sys.argv), p_min=0.02, p_max=500.0, points_id=points_id(rows))
        write_parquet(points_path, rows, points_schema(), meta)
        print(f"points   wrote {points_path}: {len(rows)} rows, {len({r['gaia_id'] for r in rows})} stars, {time.time() - t0:.0f} s", flush=True)
    for label in dict.fromkeys(r["n_obs"] for r in rows):
        n = [r["n_points"] for r in rows if r["n_obs"] == label]
        print(f"  N = {label:>4s}: {len(n)} stars" + (f", {int(np.median(n))} points in the median" if label == "all" else ""), flush=True)

    written = [str(points_path)]
    for ck in a.ckpts:
        t0 = time.time()
        cands, notes = model_candidates(ck, rows, a.k, a.min_sep, a.norm, a.batch_size, dev, min_rayleigh=a.min_rayleigh)
        if abs(notes["ckpt_window"] - float(rows[0]["window"] if rows else a.window)) > 1e-6:
            print(f"NOTE: {ck} was trained on windows of {notes['ckpt_window']:g} d; the points are from windows of {rows[0]['window']:g} d", flush=True)
        tag = points_path.stem[len("points_"):] if points_path.stem.startswith("points_") else points_path.stem
        name = notes["method"].replace("model:", "model_").replace(":", "_")
        out = out_dir / f"{name}_{tag}.parquet"
        write_parquet(out, cands, candidates_schema(), dict(notes, points=str(points_path), points_meta=meta, command=" ".join(sys.argv)))
        sec = np.array([c["seconds"] for c in cands])
        low = sum(c["below_min_tokens"] for c in cands)
        print(f"model    {notes['method']} (step {notes['step']}, {dev}): wrote {out}, {len(cands)} rows, median {np.median(sec) * 1e3:.1f} ms per row, "
              f"{low} rows below {notes['min_tokens']} tokens, {time.time() - t0:.0f} s", flush=True)  # fmt: skip
        written.append(str(out))
    return written


if __name__ == "__main__":
    main()
