"""Encode a grid of windows once with a frozen encoder.

The latent of a window is the pooled CLS feature of the encoder, ``[D]`` per
window with ``D`` the width. This script lays a grid of windows over every
record of every split (``--stride`` window lengths between consecutive window
starts, the window length and token bounds from the checkpoint's
:class:`~src.FrameConfig`), encodes every window once through
:func:`experiments.checkpoint.load_encoder` and writes them to one ``latents.pt``.
The probes read that file (:mod:`experiments.period_probe`,
:mod:`experiments.eval.card_class`, :mod:`experiments.eval.card_period`,
:mod:`experiments.eval.classify_rf`).

Windows are cut with :func:`~src.frame_grid` (``fill=True``: every
window that fits, sparse or empty ones included, so a reader can skip them
by ``n_tokens``) and their starts agree with
:func:`experiments.windows.grid_starts` by construction (asserted once). A window
above ``--cap`` points is subsampled deterministically (one rng per object
seeded from ``(seed, record index)``, applied to the windows in order), so
:func:`experiments.windows.object_windows` reproduces any stored row.

The file is one dict:

- ``z`` float16 ``[N, D]``: the latents, rows grouped by split, then by
  object, then in window order;
- ``obj`` int32 ``[N]``: the record's position in ``data[split]``;
- ``win`` int16 ``[N]``: the window's index in its object's grid;
- ``start`` float32 ``[N]``: the window start in days (record time);
- ``n_tokens`` int16 ``[N]``: real points in the window before the cap;
- ``splits``: ``{split: [offset, count]}``, the rows of every split;
- ``objects``: ``{split: dict(label int64, period float32, superclass
  [str], index int64, fine [str], gaia_id [str or None])}``, one entry per
  encoded object in cache order. ``fine`` is the class name and ``gaia_id``
  the star's Gaia DR3 id; a cache from before 2026-11-23 has neither;
- ``ptr``: ``{split: int64 [n_objects + 1]}``, CSR offsets into the
  **global** rows: object ``i`` of a split owns rows ``ptr[i]:ptr[i + 1]``,
  and ``ptr[0]`` is the split's offset;
- ``meta``: ``ckpt``, ``encoder_kind``, ``dim``, ``stride``, ``window``,
  ``min_tokens`` (the checkpoint's; a window with fewer real points does
  not count as valid downstream), ``cap``, ``frames`` (the FrameConfig),
  ``created`` (encoder step and the arguments of this run), and in a
  cache made after 2026-11-23 also ``data`` (the data root), ``surveys``
  (the survey names, or None for every band) and ``classes`` (the class
  names that ``label`` indexes).

A ``latents.json`` next to it repeats the meta with the counts.

``--surveys ZTF`` (or ATLAS, ASASSN) encodes only the points of that survey.
The script prints, per split, how many stars have at least one valid window
(a window with the checkpoint's ``min_tokens`` points or more). Watch this
number for a sparse survey such as ATLAS.

    python -m experiments.eval.encode --ckpt experiments/runs/enc_j1/mae.pt
    python -m experiments.eval.encode --ckpt experiments/runs/enc_j1/mae.pt \\
        --out experiments/runs/enc_j1/latents_test.pt --splits test
    python -m experiments.eval.encode --ckpt experiments/runs/enc_j1/mae.pt \\
        --data /projects/bfrf/data/PC_matches/ZTF-ATLAS-ASASSN-min2 --surveys ATLAS \\
        --out experiments/runs/enc_j1/latents_min2_ATLAS.pt
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.checkpoint import load_encoder
from experiments.data import data_args_from, fine_class, load_data, superclass, survey_list
from src.data import PC_BANDS
from experiments.utils import add_device_arg, dump_json, get_device
from experiments.windows import WindowDataset, make_collate


def _pick(n_records: int, n: int | None, seed: int) -> list[int]:
    """The record positions :func:`experiments.data.subset` keeps (same rng)."""
    if n is None or n >= n_records:
        return list(range(n_records))
    return np.sort(np.random.default_rng(seed).choice(n_records, n, replace=False)).tolist()


def subset_points(record, band_ids=None, half=None):
    """``record`` with only the points of ``band_ids`` (None: every band) and, with ``half``, every second
    point of each band in time order (``"odd"``: the 1st, 3rd, ...; ``"even"``: the 2nd, 4th, ...). The
    values are not scaled again."""
    keep = np.ones(len(record.t), dtype=bool) if band_ids is None else np.isin(record.band, band_ids)
    if half is not None:
        if half not in ("odd", "even"):
            raise ValueError(f"half must be 'odd' or 'even', got {half!r}")
        want = 0 if half == "odd" else 1
        for b in np.unique(record.band[keep]):
            rows = np.flatnonzero(keep & (record.band == b))
            rows = rows[np.argsort(record.t[rows], kind="stable")]
            keep[rows[np.arange(len(rows)) % 2 != want]] = False
    return replace(record, t=record.t[keep], y=record.y[keep], err=record.err[keep], band=record.band[keep])


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", required=True, help="the encoder checkpoint (mae.pt)")
    p.add_argument("--out", default=None, help="default <ckpt dir>/latents.pt")
    p.add_argument(
        "--stride",
        type=float,
        default=0.25,
        help="window-start spacing in window units (the window length comes "
        "from the checkpoint)",
    )
    p.add_argument(
        "--window",
        type=float,
        default=None,
        help="window length in days (default: the checkpoint's); an encoder "
        "trained on windows of many lengths is cached once per length",
    )
    p.add_argument("--splits", nargs="+", default=["train", "validation"])
    p.add_argument("--data", default=None, help="override the checkpoint's data")
    p.add_argument(
        "--surveys",
        nargs="+",
        default=None,
        help="keep only the bands of these surveys (ZTF, ATLAS, ASASSN); 'all' = every band; default: the checkpoint's",
    )
    p.add_argument(
        "--bands",
        nargs="+",
        default=None,
        help="keep only the points of these bands, by name (g_ZTF, r_ZTF, o_ATLAS, g_ASASSN, ...). Applied after "
        "the scaling, which is per band, so a band's values are the same with and without the other bands",
    )
    p.add_argument(
        "--half",
        choices=["odd", "even"],
        default=None,
        help="keep every second point of every band (in time order): the odd or the even ones. Two caches, one "
        "of each, are two views of the same stars that share no point (the scaling still uses all points)",
    )
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--max-objects", type=int, default=None, help="cap per split")
    p.add_argument("--batch-size", type=int, default=512, help="windows per batch")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--cap",
        type=int,
        default=None,
        help="max tokens per window (default: the checkpoint's max_tokens)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="cap subsample seed (default: the checkpoint's data seed)",
    )
    add_device_arg(p)
    args = p.parse_args(argv)
    t_start = time.time()
    dev = get_device(args)
    out = Path(args.out or (Path(args.ckpt).parent / "latents.pt"))
    out.parent.mkdir(parents=True, exist_ok=True)

    enc, meta = load_encoder(args.ckpt, dev)
    cfg, spec = meta.cfg, meta.spec
    if args.window:
        cfg = replace(cfg, window=float(args.window))
    cap = cfg.max_tokens if args.cap is None else args.cap
    # Only the data source may be overridden: --seed is the cap / subset seed
    # and must not re-simulate or re-split the checkpoint's data.
    data_ns = data_args_from(
        meta.args, argparse.Namespace(data=args.data, max_rows=args.max_rows, surveys=args.surveys)
    )
    surveys = survey_list(data_ns.surveys)
    seed = args.seed if args.seed is not None else int(data_ns.seed or 0)
    data = load_data(data_ns, splits=tuple(args.splits))
    band_ids = None
    if args.bands:
        bad = sorted(set(args.bands) - set(PC_BANDS))
        if bad:
            raise SystemExit(f"unknown bands {bad}; known: {', '.join(PC_BANDS)}")
        band_ids = [PC_BANDS.index(b) for b in args.bands]
    splits = []
    for split in args.splits:
        records = data[split]
        idx = _pick(len(records), args.max_objects, seed)
        chosen = [records[i] for i in idx]
        if band_ids is not None or args.half:
            # a star with fewer than min_tokens points left cannot give a valid window: it is dropped here
            cut = [subset_points(r, band_ids, args.half) for r in chosen]
            ok = [j for j, r in enumerate(cut) if len(r.t) >= cfg.min_tokens]
            print(f"{split}: {len(ok)} of {len(cut)} stars keep at least {cfg.min_tokens} points "
                  f"(bands {args.bands or 'all'}, half {args.half or 'no'})")
            chosen, idx = [cut[j] for j in ok], [idx[j] for j in ok]
        splits.append((split, chosen, idx))
    print(
        f"encoder {enc.kind} (step {meta.step}, dim {enc.dim}) from {args.ckpt}; "
        f"window {cfg.window} d, stride {args.stride}, cap {cap}; "
        + ", ".join(f"{s} {len(r)} objects" for s, r, _ in splits)
        + f"; loaded in {time.time() - t_start:.0f}s"
    )
    ds = WindowDataset(splits, cfg, args.stride, cap, seed)
    loader = DataLoader(
        ds,
        args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=make_collate(spec),
    )
    n = ds.total
    z = torch.empty(n, enc.dim, dtype=torch.float16)
    cols = dict(
        split=torch.empty(n, dtype=torch.int64),
        obj=torch.empty(n, dtype=torch.int64),
        win=torch.empty(n, dtype=torch.int64),
        start=torch.empty(n, dtype=torch.float32),
        n_tokens=torch.empty(n, dtype=torch.int64),
    )
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    t0, row = time.time(), 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            with amp:
                zb = enc.encode([batch["tokens"].to(dev)])[:, 0]
            zb = zb.float().cpu().half()
            widx = batch["widx"]
            z[widx] = zb
            for k, v in cols.items():
                v[widx] = batch[k]
            row += len(widx)
            if (i + 1) % 50 == 0:
                print(f"  {row} / {n} windows, {time.time() - t0:.0f}s", flush=True)
    assert row == n

    # The dataset walks splits, objects and windows in order, so the rows
    # are already grouped; the CSR pointers follow from the counts.
    bounds, objects, ptr = {}, {}, {}
    for s, (split, records, idx) in enumerate(splits):
        off = ds.offsets[s]
        bounds[split] = [int(off[0]), int(off[-1] - off[0])]
        ptr[split] = torch.from_numpy(off.astype(np.int64))
        objects[split] = dict(
            label=torch.tensor([r.label for r in records], dtype=torch.int64),
            period=torch.tensor(
                [float(r.period) if r.period is not None else float("nan") for r in records],
                dtype=torch.float32,
            ),
            superclass=[superclass(r) for r in records],
            index=torch.tensor(idx, dtype=torch.int64),
            fine=[fine_class(r) for r in records],
            gaia_id=[None if r.meta.get("id") is None else str(r.meta["id"]) for r in records],
        )
        assert (cols["split"][off[0] : off[-1]] == s).all()
    valid = int((cols["n_tokens"] >= cfg.min_tokens).sum())
    # stars with at least one valid window, per split
    ok = (cols["n_tokens"] >= cfg.min_tokens).numpy()
    stars_valid = {}
    for s, (split, records, _) in enumerate(splits):
        off = ds.offsets[s]
        csum = np.concatenate([[0], np.cumsum(ok[off[0] : off[-1]])])
        stars_valid[split] = int((csum[off[1:] - off[0]] > csum[off[:-1] - off[0]]).sum())
    info = dict(
        ckpt=str(args.ckpt),
        encoder_kind=enc.kind,
        dim=int(enc.dim),
        stride=float(args.stride),
        window=float(cfg.window),
        min_tokens=int(cfg.min_tokens),
        cap=int(cap),
        frames=asdict(cfg),
        created=dict(encoder_step=meta.step, args=vars(args), seed=seed),
        data=str(data_ns.data),
        surveys=None if surveys is None else list(surveys),
        bands=None if not args.bands else list(args.bands),
        half=args.half,
        classes=list(data.classes),
    )
    state = dict(
        z=z,
        obj=cols["obj"].to(torch.int32),
        win=cols["win"].clamp(max=32767).to(torch.int16),
        start=cols["start"],
        n_tokens=cols["n_tokens"].clamp(max=32767).to(torch.int16),
        splits=bounds,
        objects=objects,
        ptr=ptr,
        meta=info,
    )
    torch.save(state, out)
    counts = dict(
        objects={s: len(r) for s, r, _ in splits},
        windows={s: b[1] for s, b in bounds.items()},
        windows_total=n,
        windows_valid=valid,
        stars_valid=stars_valid,
        gb=out.stat().st_size / 2**30,
        seconds=time.time() - t_start,
    )
    dump_json(dict(info, counts=counts), out.with_suffix(".json"))
    print(
        f"saved {out}: {sum(counts['objects'].values())} objects, {n} windows "
        f"({valid} with >= {cfg.min_tokens} points), "
        f"{counts['gb']:.2f} GB, "
        f"{counts['seconds']:.0f}s"
    )
    name = "every band" if surveys is None else "+".join(surveys)
    for split, n_ok in stars_valid.items():
        n_all = counts["objects"][split]
        print(
            f"  {split} ({name}): {n_ok} of {n_all} stars have at least one window "
            f"of {cfg.window:g} d with >= {cfg.min_tokens} points ({n_all - n_ok} have none)"
        )


if __name__ == "__main__":
    main()
