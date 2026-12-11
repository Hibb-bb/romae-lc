"""Whole light curves: the model and the classical tools on the same stars, all points, timed end to end.

The sparse test (``experiments.eval.period_windows``) gives both sides one 250-day window. Here both sides
get the WHOLE light curve of every test star.

Step 1, the points file: one row per star with every point (``n_obs = "whole"``). It has the format of the
sparse test, so ``period.run_points`` and ``period.score`` read it as it is.

Step 2, the model. It reads windows, so a star is cut into the windows of the evaluation grid (the window
length of the checkpoint, starts every ``--stride`` windows, at most ``max_tokens`` points per window, as in
training). The star is standardised once on all its points, as in training. The spectral layer gives one
score per trial frequency for every window. The windows of a star are combined into one row of scores:

  avg    mean of the scores (logits) over the windows
  avgp   mean of the probabilities (softmax) over the windows
  best   the scores of the window with the largest peak probability

The candidates are the best distinct peaks of the combined row, with the peak rule of the sparse test
(the baseline is that of the whole light curve). One candidates file per checkpoint and rule, method name
``model:<run>:<rule>``.

Time: ``seconds`` of a row is END TO END for the star: standardising, cutting the windows, making the
tokens, the encoder, combining and picking the peaks. Stars are run in groups (``--group`` stars), the time
of a group is divided by its stars. The three rules share one encoder pass, so each gets the same time.
The first group runs once before the clock starts.

    python -m experiments.eval.period_whole --ckpts experiments/runs/enc_o3_ph/mae.pt
    # then, classical side and the tables:  LABEL=whole BACKEND=gpu sbatch period/jobs/points.sh
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.checkpoint import load_encoder
from experiments.data import norm_kwargs, survey_list
from experiments.eval.common_eval import run_name, spectral_layers
from experiments.eval.period_windows import (OUT_DIR, _sync, candidates_schema, points_id, points_schema, read_parquet, row_baseline,
                                             survey_tag, top_peaks, write_parquet)  # fmt: skip
from experiments.utils import add_device_arg, get_device
from experiments.windows import object_windows
from src import PC_BANDS, FrameConfig, Record, load_pc, normalize

LABEL = "whole"
RULES = ("avg", "avgp", "best")


def whole_row(rec: Record) -> dict:
    """One star as a row of the points file: every point, in time order."""
    gid = rec.meta.get("id")
    i = np.lexsort((rec.band, rec.t))
    t0 = float(rec.meta.get("t0", 0.0))
    mjd = rec.t[i].astype(np.float64) + t0
    bands = [PC_BANDS[b] for b in rec.band[i]]
    return dict(
        gaia_id="" if gid is None else str(gid), class_str=str(rec.meta.get("class_str", "")),
        superclass_str=str(rec.meta.get("superclass_str", "")), period_true=float(rec.period),
        survey="+".join(sorted({b.rsplit("_", 1)[-1] for b in bands})), n_obs=LABEL, n_points=int(len(i)),
        n_window=int(len(i)), window_start=float(mjd[0]) if len(mjd) else 0.0,
        window=float(mjd[-1] - mjd[0]) if len(mjd) else 0.0, mjd=mjd.tolist(),
        mag=(-rec.y[i].astype(np.float64)).tolist(), mag_err=rec.err[i].astype(np.float64).tolist(), band=bands,
    )  # fmt: skip


def star_frames(row: dict, cfg: FrameConfig, stride: float, seed: int, index: int, windows=None, norm_kw=None) -> list[tuple]:
    """The windows of one star as the tokenizer takes them. The star is standardised on all its points.
    Windows with fewer than ``min_tokens`` points are left out; a star without any such window keeps its
    fullest one.

    ``windows``: window lengths in days. The star is cut at every length that its time span can host (and
    always at ``cfg.window``), and all these windows are returned together. None = only ``cfg.window``.
    ``norm_kw``: the scaling the checkpoint was trained with (:func:`experiments.data.norm_kwargs`)."""
    if windows:
        span = float(max(row["mjd"]) - min(row["mjd"])) if len(row["mjd"]) else 0.0
        lengths = sorted({float(cfg.window)} | {float(w) for w in windows if w <= span})
        out = []
        for w in lengths:
            out += star_frames(row, dataclasses.replace(cfg, window=w, windows=None), stride, seed, index, norm_kw=norm_kw)
        return out
    t = (np.asarray(row["mjd"], dtype=np.float64) - float(row["window_start"])).astype(np.float32)
    y = (-np.asarray(row["mag"], dtype=np.float64)).astype(np.float32)
    err = np.asarray(row["mag_err"], dtype=np.float64).astype(np.float32)
    band = np.array([PC_BANDS.index(b) for b in row["band"]], dtype=np.int64)
    rec = normalize(Record(t, y, err, band, 0, float(row["period_true"])), **(norm_kw or {}))
    _, frames, n_tokens = object_windows(rec, cfg, stride, cfg.max_tokens, seed, index)  # the checkpoint's own window settings
    n_tokens = np.asarray(n_tokens)
    keep = np.flatnonzero(n_tokens >= cfg.min_tokens)
    if keep.size == 0:
        keep = np.array([int(np.argmax(n_tokens))])
    return [frames[i] for i in keep]


def combine(logits: torch.Tensor, owner: torch.Tensor, n_stars: int) -> dict[str, torch.Tensor]:
    """``logits [W, K]`` of the windows and the star of every window -> one row ``[n_stars, K]`` per rule."""
    logits = logits.double()
    count = torch.zeros(n_stars, dtype=torch.float64, device=logits.device).index_add_(0, owner, torch.ones_like(owner, dtype=torch.float64))
    zero = torch.zeros(n_stars, logits.shape[1], dtype=torch.float64, device=logits.device)
    prob = torch.softmax(logits, -1)
    avg = zero.clone().index_add_(0, owner, logits) / count[:, None]
    avgp = (zero.clone().index_add_(0, owner, prob) / count[:, None]).clamp_min(1e-300).log()
    peak = prob.max(-1).values
    best_w = torch.zeros(n_stars, dtype=torch.long, device=logits.device)
    best_p = torch.full((n_stars,), -1.0, dtype=torch.float64, device=logits.device)
    for w in range(logits.shape[0]):  # few hundred windows per group: a plain loop is fine and exact
        s = int(owner[w])
        if peak[w] > best_p[s]:
            best_p[s], best_w[s] = peak[w], w
    return dict(avg=avg, avgp=avgp, best=logits[best_w])


@torch.no_grad()
def model_whole(ckpt, rows: list[dict], stride: float, k: int, min_sep: float, min_rayleigh: float, group: int,
                batch_size: int, seed: int, dev, windows=None) -> tuple[dict[str, list[dict]], dict]:  # fmt: skip
    """The encoder of ``ckpt`` on the whole light curves. Returns ``({rule: candidate rows}, notes)``.
    ``windows``: see :func:`star_frames`; None = the lengths the checkpoint was trained with."""
    enc, meta = load_encoder(ckpt, dev)
    spec, cfg = meta.spec, meta.cfg
    windows = (cfg.windows if windows is None else [w for w in windows if w > 0]) or None
    norm_kw = norm_kwargs(meta.args)
    if not spectral_layers(enc):
        raise ValueError(f"{ckpt} has no spectral layer")
    name = run_name(ckpt)
    out: dict[str, list[dict]] = {r: [] for r in RULES}
    n_windows, layer = [], None
    for lo in range(0, len(rows), group):
        part = rows[lo : lo + group]
        for attempt in (0, 1) if lo == 0 else (1,):  # the first group runs once before the clock starts
            _sync(dev)
            t0 = time.perf_counter()
            frames, owner = [], []
            for j, row in enumerate(part):
                f = star_frames(row, cfg, stride, seed, lo + j, windows, norm_kw)
                frames.extend(f)
                owner.extend([j] * len(f))
            logits = []
            for b in range(0, len(frames), batch_size):
                tokens = spec.tokens(frames[b : b + batch_size]).to(dev)
                for m in spectral_layers(enc):
                    m.last_logits = None
                enc.encode([tokens])
                layer = spectral_layers(enc, ran=True)[0]
                logits.append(layer.last_logits.float())
            own = torch.tensor(owner, device=dev)
            rows_k = combine(torch.cat(logits), own, len(part))
            base = torch.tensor([row_baseline(r) for r in part], dtype=torch.float64, device=dev)
            picked = {r: [x.cpu().numpy() for x in top_peaks(v.float(), layer, k, min_sep, baseline=base, min_rayleigh=min_rayleigh)] for r, v in rows_k.items()}
            _sync(dev)
            seconds = (time.perf_counter() - t0) / len(part)
        counts = np.bincount(np.asarray(owner), minlength=len(part))
        n_windows.extend(counts.tolist())
        for rule, (periods, logit, prob, mass) in picked.items():
            for j, row in enumerate(part):
                good = np.isfinite(periods[j])
                out[rule].append(dict(
                    gaia_id=row["gaia_id"], method=f"model:{name}:{rule}", period_true=row["period_true"],
                    periods=periods[j][good].tolist(), scores=logit[j][good].tolist(), class_str=row["class_str"],
                    superclass_str=row["superclass_str"], seconds=float(seconds), n_points=int(row["n_points"]),
                    n_freq=int(layer.n_bins), band="+".join(dict.fromkeys(row["band"])), backend=str(torch.device(dev).type),
                    grid_capped=False, error="", n_obs=row["n_obs"], probs=prob[j][good].tolist(),
                    peak_mass=mass[j][good].tolist(), conf_max_prob=float(prob[j][0]), conf_entropy=float("nan"),
                    below_min_tokens=bool(row["n_points"] < cfg.min_tokens), window_start=row["window_start"], survey=row["survey"],
                ))  # fmt: skip
    notes = dict(ckpt=str(ckpt), step=meta.step, norm="star", k=k, min_sep=min_sep, min_rayleigh=min_rayleigh,
                 points_id=points_id(rows), p_min=layer.p_min, p_max=layer.p_max, n_bins=layer.n_bins,
                 min_tokens=cfg.min_tokens, max_tokens=cfg.max_tokens, ckpt_window=cfg.window, stride=stride,
                 windows=list(windows) if windows else None,
                 group=group, windows_per_star_median=float(np.median(n_windows)), windows_total=int(np.sum(n_windows)),
                 device=str(dev), refine=True, seconds="end to end per star: windows, tokens, encoder, combining, peaks")  # fmt: skip
    return out, notes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpts", nargs="*", default=[], help="checkpoints (mae.pt); none = only the points file")
    p.add_argument("--data", default=None, help="data root; default = the first checkpoint's")
    p.add_argument("--surveys", nargs="+", default=None, help="keep only the bands of these surveys; default: the first checkpoint's")
    p.add_argument("--split", default="test")
    p.add_argument("--max-stars", type=int, default=None)
    p.add_argument("--min-points", type=int, default=8)
    p.add_argument("--stride", type=float, default=0.25, help="spacing of the window starts, in windows")
    p.add_argument("--windows", type=float, nargs="+", default=None, metavar="DAYS",
                   help="window lengths to cut every star at (all windows of all lengths are combined). Default: the lengths the "
                   "checkpoint was trained with (--windows of the run), else only its window. '--windows 0' = only its window")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--min-sep", type=float, default=0.005)
    p.add_argument("--min-rayleigh", type=float, default=3.0)
    p.add_argument("--group", type=int, default=16, help="stars per timed group")
    p.add_argument("--batch-size", type=int, default=256, help="windows per encoder pass")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label", default=None, help="a word for the file names, for example syn for a synthetic set (else two data roots with the same survey share a file)")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--fresh", action="store_true", help="make the points file again")
    add_device_arg(p)
    a = p.parse_args(argv)
    dev = get_device(a)
    data, surveys = a.data, a.surveys
    if (data is None or surveys is None) and a.ckpts:
        saved = load_encoder(a.ckpts[0], "cpu")[1].args
        data = data or saved.get("data")
        surveys = surveys if surveys is not None else saved.get("surveys")
    surveys = survey_list(surveys)
    tag = f"{a.split}_{survey_tag(surveys)}" + (f"_stars{a.max_stars}" if a.max_stars else "") + (f"_{a.label}" if a.label else "") + f"_{LABEL}"
    out_dir = Path(a.out_dir)
    points_path = out_dir / f"points_{tag}.parquet"
    if points_path.is_file() and not a.fresh:
        rows, meta = read_parquet(points_path)
        print(f"points   read {points_path}: {len(rows)} stars", flush=True)
    else:
        if data is None:
            p.error("no data root: give --data or --ckpts")
        recs = load_pc(data, a.split, label_field="class_str", max_rows=a.max_stars, min_points=a.min_points, surveys=surveys)
        rows = [whole_row(r) for r in recs]
        meta = dict(data=str(data), split=a.split, surveys=None if surveys is None else list(surveys), ns=[LABEL],
                    max_stars=a.max_stars, min_points=a.min_points, command=" ".join(sys.argv), p_min=0.02, p_max=500.0,
                    points_id=points_id(rows))  # fmt: skip
        write_parquet(points_path, rows, points_schema(), meta)
        print(f"points   wrote {points_path}: {len(rows)} stars", flush=True)
    n = np.array([r["n_points"] for r in rows])
    print(f"  points per star: median {int(np.median(n))}, 10 % {int(np.percentile(n, 10))}, 90 % {int(np.percentile(n, 90))}", flush=True)
    written = [str(points_path)]
    for ck in a.ckpts:
        t0 = time.time()
        cands, notes = model_whole(ck, rows, a.stride, a.k, a.min_sep, a.min_rayleigh, a.group, a.batch_size, a.seed, dev, a.windows)
        for rule, c in cands.items():
            out = out_dir / f"model_{run_name(ck)}_{rule}_{tag}.parquet"
            write_parquet(out, c, candidates_schema(), dict(notes, method=f"model:{run_name(ck)}:{rule}", rule=rule, points=str(points_path), points_meta=meta, command=" ".join(sys.argv)))
            written.append(str(out))
        sec = np.array([c["seconds"] for c in cands[RULES[0]]])
        print(f"model    {run_name(ck)} (step {notes['step']}, {dev}): {len(rows)} stars, {notes['windows_total']} windows "
              f"({notes['windows_per_star_median']:.0f} per star in the median), end to end {np.mean(sec) * 1e3:.1f} ms per star "
              f"= {1 / np.mean(sec):.0f} stars per second, {time.time() - t0:.0f} s in all", flush=True)  # fmt: skip
    print(json.dumps(written))
    return written


if __name__ == "__main__":
    main()
