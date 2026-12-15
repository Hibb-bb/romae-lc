"""Features of the variable stars of ELAsTiCC (simulated LSST) from a frozen encoder, for the few-label test.

ELAsTiCC is a survey the encoder never saw: six LSST bands, the LSST cadence, simulated stars (so no star of
it can be in the training set). This script turns its variable stars into our records, runs the frozen
encoder on the grid windows and writes the mean window latent of every star:

    OUT/mean/train.npz, OUT/mean/test.npz    ids, labels, features (the encoder)
    OUT/hand/train.npz, OUT/hand/test.npz    the same stars, experiments.probes.hand_features (no model)

``python -m experiments.eval.few_label --sets mean=OUT/mean hand=OUT/hand --out ...`` reads them.

From difference flux to magnitudes. ELAsTiCC gives the flux of the difference image, which swings around
zero for a variable star. The total flux is the flux of the reference image plus the difference flux, with
the reference brightness of the band from ``SIM_TEMPLATEMAG_<band>`` (zero point 27.5):

    total = 10 ** (-0.4 * (template_mag - 27.5)) + FLUXCAL        m = 27.5 - 2.5 log10(total)

and the error ``2.5 / ln(10) * FLUXCALERR / total``. A point is dropped when its total flux is below
``--min-snr`` times its error (no magnitude exists for a flux of zero or less), when it is saturated
(PHOTFLAG bit 1024), or when the band has no reference brightness. The reference brightness is a column of
the simulation. For a real survey it is measured on the reference image, so using it is fair, but say so.

Where the data are. The reader expects a folder with ``train.parquet`` and ``test.parquet`` (the cleaned
ELAsTiCC tables: one row per object, with ``SNID``, ``ELASTICC_class``, the list columns ``MJD``, ``FLUXCAL``,
``FLUXCALERR``, ``BAND``, ``PHOTFLAG`` and the six ``SIM_TEMPLATEMAG_<band>``). The default is
``/projects/bfrf/ELAsTiCC``. On another machine: ``export ELASTICC_DATA_ROOT=/path/to/ELAsTiCC``, or give
``--root /path/to/ELAsTiCC`` (the flag wins). ``val.parquet`` is not needed.

``SIM_MAGOBS`` (the true brightness without noise) is never read: :data:`COLUMNS` is the whole list.

The bands go to the encoder as wavelengths (the LSST table replaces the checkpoint's band table), the
scaling is the checkpoint's. ``--bands g r`` keeps the two bands the encoder knows from ZTF.

    python -m experiments.eval.elasticc_feats --ckpt experiments/runs/R/mae.pt --out experiments/results/elasticc/R
"""
from __future__ import annotations

import argparse, os, time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import Record, normalize
from src.tokenize import BAND_WAVELENGTHS_NM

#: The folder with train.parquet and test.parquet. On another machine: ``export ELASTICC_DATA_ROOT=/path``.
ROOT = os.environ.get("ELASTICC_DATA_ROOT", "/projects/bfrf/ELAsTiCC").rstrip("/")
BANDS = ("u", "g", "r", "i", "z", "Y")
WAVELENGTHS = {b: BAND_WAVELENGTHS_NM["LSST_" + b.lower()] for b in BANDS}
#: the classes of ELAsTiCC that are variable stars. The first four are periodic.
PERIODIC = ("EB", "RRL", "Cepheid", "d-Sct")
VARIABLE = PERIODIC + ("dwarf-nova", "Mdwarf-flare")
COLUMNS = ["SNID", "ELASTICC_class", "MJD", "FLUXCAL", "FLUXCALERR", "BAND", "PHOTFLAG"] + [f"SIM_TEMPLATEMAG_{b}" for b in BANDS]
ZERO_POINT = 27.5
SATURATED = 1024


def to_magnitudes(flux, flux_err, band, flags, template_mag: dict, min_snr: float = 3.0):
    """Difference flux -> magnitudes. ``band``: band names per point; ``template_mag``: {band name: mag}.
    Returns ``(keep [N] bool, mag [N], mag_err [N])``; the values of a dropped point are NaN."""
    flux, flux_err = np.asarray(flux, np.float64), np.asarray(flux_err, np.float64)
    band, flags = np.asarray(band), np.asarray(flags, np.int64)
    ref = np.full(len(flux), np.nan)
    for b, m in template_mag.items():
        if m is not None and np.isfinite(m) and 0.0 < m < 40.0:  # 99 and the like: no reference brightness
            ref[band == b] = 10.0 ** (-0.4 * (m - ZERO_POINT))
    total = ref + flux
    keep = np.isfinite(total) & np.isfinite(flux_err) & (flux_err > 0) & ((flags & SATURATED) == 0)
    keep &= np.where(keep, total, -1.0) > min_snr * np.where(keep, flux_err, 1.0)
    mag = np.where(keep, ZERO_POINT - 2.5 * np.log10(np.where(keep, total, 1.0)), np.nan)
    err = np.where(keep, 2.5 / np.log(10.0) * flux_err / np.where(keep, total, 1.0), np.nan)
    return keep, mag, err


def to_record(row: dict, bands=BANDS, min_snr: float = 3.0):
    """One ELAsTiCC row -> a record in magnitudes (band ids index :data:`BANDS`), or None without a point.
    Points are grouped by band and sorted in time within a band; time counts from the star's first point."""
    names = np.asarray(row["BAND"])
    keep, mag, err = to_magnitudes(row["FLUXCAL"], row["FLUXCALERR"], names, row["PHOTFLAG"], {b: row[f"SIM_TEMPLATEMAG_{b}"] for b in bands}, min_snr)
    keep &= np.isin(names, bands)
    if not keep.any():
        return None
    t = np.asarray(row["MJD"], np.float64)
    ids = np.array([BANDS.index(b) if b in BANDS else -1 for b in names])
    order = np.lexsort((t, ids))
    order = order[keep[order]]
    t0 = t[order].min()
    return Record(t=(t[order] - t0).astype(np.float32), y=mag[order].astype(np.float32), err=err[order].astype(np.float32), band=ids[order].astype(np.int64),
                  label=-1, period=float("nan"), meta=dict(id=str(row["SNID"]), class_str=str(row["ELASTICC_class"]), n_raw=int(len(t)), n_kept=int(keep.sum())))


def read_split(root, split, classes, max_per_class, seed, bands=BANDS, min_snr=3.0, min_points=16):
    """Records of ``classes`` from ``root/<split>.parquet``: at most ``max_per_class`` stars per class
    (a seeded choice). Reads only :data:`COLUMNS`. Returns ``(records, counts)``."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(Path(root) / f"{split}.parquet"))
    assert "SIM_MAGOBS" not in COLUMNS
    cls = pf.read(columns=["ELASTICC_class"]).column(0).to_numpy(zero_copy_only=False).astype(str)
    rng = np.random.default_rng(seed)
    rows = []
    for c in classes:
        idx = np.flatnonzero(cls == c)
        rows.append(idx if not max_per_class or len(idx) <= max_per_class else rng.choice(idx, max_per_class, replace=False))
    rows = np.sort(np.concatenate(rows))
    recs, counts, lo = [], dict(rows=int(len(rows)), no_point=0, too_few_points=0, points_raw=0, points_kept=0), 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        take = rows[(rows >= lo) & (rows < lo + n)] - lo
        lo += n
        if len(take) == 0:
            continue
        for row in pf.read_row_group(g, columns=COLUMNS).take(take).to_pylist():
            r = to_record(row, bands, min_snr)
            counts["points_raw"] += len(row["MJD"])
            if r is None:
                counts["no_point"] += 1
            elif r.n < min_points:
                counts["too_few_points"] += 1
            else:
                counts["points_kept"] += r.n
                recs.append(r)
    counts["stars"] = len(recs)
    return recs, counts


def encode_mean(enc, spec, cfg, records, stride, batch_size, dev, workers=0):
    """The mean latent over the valid grid windows of every record: ``(features [n, dim], valid windows [n])``.
    A record without a valid window has 0 windows and a row of zeros."""
    from experiments.windows import WindowDataset, make_collate

    ds = WindowDataset([("x", records, list(range(len(records))))], cfg, stride, cfg.max_tokens, 0)
    loader = DataLoader(ds, batch_size, shuffle=False, num_workers=workers, collate_fn=make_collate(spec))
    total = np.zeros((len(records), enc.dim), np.float64)
    count = np.zeros(len(records), np.int64)
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    t0, done = time.time(), 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            with amp:
                z = enc.encode([batch["tokens"].to(dev)])[:, 0].float().cpu().numpy()
            ok = (batch["n_tokens"] >= cfg.min_tokens).numpy()
            obj = batch["obj"].numpy()
            np.add.at(total, obj[ok], z[ok])
            np.add.at(count, obj[ok], 1)
            done += len(obj)
            if (i + 1) % 100 == 0:
                print(f"  {done} / {ds.total} windows, {time.time() - t0:.0f}s", flush=True)
    return (total / np.maximum(count, 1)[:, None]).astype(np.float32), count


def main(argv=None):
    from experiments.checkpoint import load_encoder
    from experiments.utils import add_device_arg, get_device
    from experiments.data import norm_kwargs
    from experiments.probes import hand_features
    from experiments.windows import TokenSpec

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="the encoder checkpoint (mae.pt)")
    p.add_argument("--out", required=True, help="folder; mean/ and hand/ are written there")
    p.add_argument("--root", default=ROOT, help="folder with train.parquet and test.parquet (default: $ELASTICC_DATA_ROOT, else /projects/bfrf/ELAsTiCC)")
    p.add_argument("--classes", nargs="+", default=list(VARIABLE), help=f"default the variable stars: {' '.join(VARIABLE)}")
    p.add_argument("--bands", nargs="+", default=list(BANDS), choices=BANDS, help="keep only these LSST bands")
    p.add_argument("--max-per-class", type=int, nargs=2, default=[2000, 2000], metavar=("TRAIN", "TEST"), help="stars per class; 0 = all")
    p.add_argument("--min-snr", type=float, default=3.0, help="a point needs a total flux of this many errors")
    p.add_argument("--stride", type=float, default=0.25, help="window-start spacing in window lengths")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    add_device_arg(p)
    args = p.parse_args(argv)
    missing = [f for f in ("train.parquet", "test.parquet") if not (Path(args.root) / f).is_file()]
    if missing:
        raise SystemExit(f"no {' and '.join(missing)} in {args.root}: set ELASTICC_DATA_ROOT or give --root (the folder of the cleaned ELAsTiCC tables)")
    t0 = time.time()
    dev = get_device(args)
    enc, meta = load_encoder(args.ckpt, dev)
    cfg = meta.cfg
    # the LSST bands as wavelengths; everything else of the token settings is the checkpoint's
    spec = TokenSpec(dict(meta.spec.tokenize, band_wavelengths={i: WAVELENGTHS[b] for i, b in enumerate(BANDS)}), meta.spec.err_stats, meta.spec.err_zero)
    scaling = norm_kwargs(meta.args)
    out = Path(args.out)
    band_ids = [BANDS.index(b) for b in args.bands]
    info = {}
    for split, cap in (("train", args.max_per_class[0]), ("test", args.max_per_class[1])):
        recs, counts = read_split(args.root, split, args.classes, cap, args.seed, tuple(args.bands), args.min_snr, cfg.min_tokens)
        print(f"{split}: {counts}; read in {time.time() - t0:.0f}s", flush=True)
        scaled = [normalize(r, **scaling) for r in recs]
        feats, n_win = encode_mean(enc, spec, cfg, scaled, args.stride, args.batch_size, dev, args.workers)
        ok = n_win > 0
        counts["no_valid_window"] = int((~ok).sum())
        counts["windows_per_star"] = float(n_win[ok].mean()) if ok.any() else 0.0
        ids = np.array([r.meta["id"] for r in recs])[ok]
        labels = np.array([r.meta["class_str"] for r in recs])[ok]
        hand = np.stack([hand_features(r, band_ids) for r, k in zip(scaled, ok) if k]).astype(np.float32)
        for name, x in (("mean", feats[ok]), ("hand", hand)):
            (out / name).mkdir(parents=True, exist_ok=True)
            np.savez(out / name / f"{split}.npz", ids=ids, labels=labels, features=x)
        counts["per_class"] = {c: int((labels == c).sum()) for c in args.classes}
        info[split] = counts
        print(f"{split}: {int(ok.sum())} stars with a valid window ({counts['no_valid_window']} without), {counts['windows_per_star']:.1f} windows per star, "
              f"{counts['points_kept'] / max(counts['points_raw'], 1):.2f} of the points kept; {counts['per_class']}; {time.time() - t0:.0f}s", flush=True)
    from experiments.eval.common_eval import write_json

    write_json(out / "info.json", dict(ckpt=str(args.ckpt), step=meta.step, root=args.root, classes=args.classes, bands=args.bands, min_snr=args.min_snr,
                                       stride=args.stride, window=float(cfg.window), min_tokens=int(cfg.min_tokens), scaling=scaling or "standard", splits=info, seconds=time.time() - t0))
    print(f"wrote {out} in {time.time() - t0:.0f}s")
    return info


if __name__ == "__main__":
    main()
