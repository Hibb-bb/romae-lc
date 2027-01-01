"""Translate, then encode: what would this star look like in another survey?

A readout fitted on one survey does not move well to a survey the encoder never saw. This script tests a
different use of the model: the encoder says what the curve shows, the PREDICTOR carries the star over to a
survey the readout knows, and only then the readout is applied. Nothing is trained here.

For every window of the source survey (``--data-from``, for example ATLAS):

1. The window is the context, as it is.
2. A window of a random OTHER star of the target survey (``--data-to``, for example ZTF) gives the times,
   the bands and the error bars to predict at: the "template". It is drawn from the target survey's TRAIN
   stars with a fixed seed, so it says nothing about the source star.
3. The predictor gives the target of every template point (the mask tokens sit at the template's times and
   bands, as in training).
4. The target of a point is a fixed function of its brightness alone (the tied target with
   ``target_input`` "embed" or "mag"). It is read back by a table: the brightness whose target is nearest.
   No decoder is fitted.
5. The predicted curve (the template's times, bands and error bars, the predicted brightness) is encoded.
   Its CLS feature is the window's latent.

The output is a latent cache in the format of :mod:`experiments.eval.encode`, with the stars and windows of
the SOURCE survey. So :mod:`experiments.eval.card_xsurvey` reads it as any other cache:

    python -m experiments.eval.translate --ckpt R/mae.pt --data-from D/ATLASxPC --data-to D/ZTFxPC \\
        --out R/latents_v2_ATLAS-as-ZTF.pt
    python -m experiments.eval.card_xsurvey --fit R/latents_v2_ZTF.pt --score R/latents_v2_ATLAS-as-ZTF.pt \\
        --score-split validation

``--data-from`` equal to ``--data-to`` is the control: a ZTF curve carried over to another ZTF sampling.
What that loses is the cost of the translation step itself (the predicted curve has no noise and the
predictor is not perfect), without any change of survey.

``--noise S``: Gaussian noise of S times the template's error bar is added to the predicted curve before it
is encoded (0, the default: the curve is the predictor's mean). The error bars given to the encoder are the
template's in magnitudes in both cases.

A window with fewer real points than the checkpoint's ``min_tokens`` is not translated: its row is 0 and a
reader skips it by ``n_tokens``, as in the plain cache.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.checkpoint import load_encoder
from experiments.data import data_args_from, fine_class, load_data, superclass
from experiments.eval.common_eval import spectral_layers
from experiments.utils import add_device_arg, dump_json, get_device
from experiments.windows import WindowDataset, make_collate
from src.tokenize import Tokens


@torch.no_grad()
def target_table(model, n_channels: int, dev, lo: float = -6.0, hi: float = 6.0, n: int = 6001):
    """``(x [n], T [n, proj_dim])``: the tied target of a point of brightness ``x`` (the model's unit), on a
    grid. The tied target must read the brightness alone, else one brightness has many targets."""
    if not getattr(model, "target_tied", False) or model.target_input not in ("embed", "mag"):
        raise SystemExit("translate needs a tied target that reads the brightness alone (target_input 'embed' or 'mag')")
    x = torch.linspace(lo, hi, n, device=dev)
    v = torch.zeros(1, n, n_channels, device=dev)
    v[0, :, 0] = x
    return x, model.tied_target(v)[0].float()


def read_back(pred: torch.Tensor, x: torch.Tensor, table: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """The brightness whose target is nearest to each predicted target: ``pred [..., D]`` -> ``[...]``."""
    flat = pred.reshape(-1, pred.shape[-1]).float()
    out = torch.empty(len(flat), device=pred.device)
    for i in range(0, len(flat), chunk):
        out[i : i + chunk] = x[torch.cdist(flat[i : i + chunk], table).argmin(1)]
    return out.reshape(pred.shape[:-1])


def template_pool(records, cfg, spec, cap: int, seed: int, n_stars: int, workers: int = 0) -> list:
    """The valid windows of ``n_stars`` random records as ``(values [n, C], positions [A, n], sigma [n])``
    tensors without padding (windows that do not overlap)."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(records), min(n_stars, len(records)), replace=False)).tolist()
    ds = WindowDataset([("template", [records[i] for i in idx], idx)], cfg, 1.0, cap, seed)
    pool = []
    for b in DataLoader(ds, 256, shuffle=False, num_workers=workers, collate_fn=make_collate(spec)):
        tok = b["tokens"]
        for r in np.flatnonzero((b["n_tokens"] >= cfg.min_tokens).numpy()):
            n = int((~tok.pad_mask[r]).sum())
            pool.append((tok.values[r, :n].clone(), tok.positions[r, :, :n].clone(), tok.extras[r, :n].clone()))
    if not pool:
        raise SystemExit(f"no template window with at least {cfg.min_tokens} points")
    return pool


def stack_templates(pool: list, picks) -> tuple:
    """Padded ``(values [b, k, C], positions [b, A, k], pad [b, k], sigma [b, k])`` of the chosen templates."""
    rows = [pool[int(i)] for i in picks]
    k = max(v.shape[0] for v, _, _ in rows)
    b, c, a = len(rows), rows[0][0].shape[1], rows[0][1].shape[0]
    values = torch.zeros(b, k, c)
    positions = torch.zeros(b, a, k, dtype=rows[0][1].dtype)
    pad = torch.ones(b, k, dtype=torch.bool)
    sigma = torch.ones(b, k)
    for j, (v, p, s) in enumerate(rows):
        n = v.shape[0]
        values[j, :n], positions[j, :, :n], pad[j, :n], sigma[j, :n] = v, p, False, s
    return values, positions, pad, sigma


@torch.no_grad()
def translate_batch(enc, spec, tok: Tokens, tmpl: tuple, table: tuple, asinh: bool, noise: float, gen, dev) -> tuple:
    """The latent ``[b, dim]`` of the predicted curve of every row, and the predicted brightness ``[b, k]``.

    ``tok``: the source windows (every row has real points). ``tmpl``: :func:`stack_templates` of the same
    number of rows."""
    model = enc.model
    values, positions, pad = tok.values.to(dev), tok.positions.to(dev), tok.pad_mask.to(dev)
    t_val, t_pos, t_pad, t_sig = (x.to(dev) for x in tmpl)
    b, n, k = values.shape[0], values.shape[1], t_val.shape[1]
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    # 1. the predictor: the source window is visible, the mask tokens sit at the template's times and bands
    #    (the hidden values are not read by the context encoder; they only make targets that are not used)
    all_values = torch.cat([values, torch.zeros_like(t_val)], 1)
    all_pos = torch.cat([positions, t_pos.to(positions.dtype)], 2)
    all_pad = torch.cat([pad, t_pad], 1)
    mask = torch.cat([torch.zeros(b, n, dtype=torch.bool, device=dev), torch.ones(b, k, dtype=torch.bool, device=dev)], 1)
    for layer in spectral_layers(model):
        layer.last_logits = None
    with amp:
        out = model(all_values, all_pos, all_pad, mask)
    # 2. the predicted targets back to brightness
    x_hat = read_back(out.pred, *table)
    # 3. the error bars of the template, in magnitudes, at the predicted brightness
    #    (asinh scaling: sigma_model = sigma_mag / (soft * cosh(x)), so the ratio of the two cosh moves it)
    sig = t_sig.float() * (torch.cosh(t_val[..., 0].float()) / torch.cosh(x_hat) if asinh else 1.0)
    if noise > 0:
        x_hat = x_hat + noise * sig * torch.randn(sig.shape, generator=gen).to(dev)
    mu, sd = spec.err_stats
    e = ((sig.clamp_min(1e-12).log() - mu) / sd).masked_fill(t_pad, 0.0)
    new_values = torch.stack([x_hat.masked_fill(t_pad, 0.0), e], -1).to(values.dtype)
    # 4. the predicted curve through the encoder
    with amp:
        z = enc.encode([Tokens(new_values, t_pos, t_pad)])[:, 0]
    return z.float(), x_hat


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="the checkpoint (mae.pt) of a model with a predictor and a tied target")
    p.add_argument("--data-from", required=True, help="the data folder of the source survey (its windows are the context)")
    p.add_argument("--data-to", required=True, help="the data folder of the target survey (its windows are the templates)")
    p.add_argument("--out", required=True, help="the latent cache to write")
    p.add_argument("--splits", nargs="+", default=["validation"], help="splits of the source survey")
    p.add_argument("--template-split", default="train", help="split of the target survey the templates come from")
    p.add_argument("--n-templates", type=int, default=2000, help="target stars whose windows are the templates")
    p.add_argument("--noise", type=float, default=0.0, help="noise added to the predicted curve, in units of the template's error bar")
    p.add_argument("--stride", type=float, default=0.25, help="window-start spacing of the source windows, in window units")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--max-objects", type=int, default=None, help="cap per split (the first stars)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="which templates, which template goes to which window, the noise")
    add_device_arg(p)
    args = p.parse_args(argv)
    t_start = time.time()
    dev = get_device(args)
    enc, meta = load_encoder(args.ckpt, dev)
    model = enc.model
    model.eval()
    cfg, spec = meta.cfg, meta.spec
    if spec.err_stats is None or spec.err_zero:
        raise SystemExit("translate needs a model with the error channel")
    asinh = str(getattr(meta.args, "norm", "")) == "asinh"
    table = target_table(model, spec.n_channels, dev)

    def load(root, splits):
        ns = data_args_from(meta.args, argparse.Namespace(data=root, max_rows=args.max_rows, surveys=["all"]))
        return load_data(ns, splits=tuple(splits)), ns

    data_to, _ = load(args.data_to, [args.template_split])
    pool = template_pool(data_to[args.template_split], cfg, spec, cfg.max_tokens, args.seed, args.n_templates, args.workers)
    del data_to
    data, ns = load(args.data_from, args.splits)
    splits = []
    for split in args.splits:
        records = data[split][: args.max_objects] if args.max_objects else data[split]
        splits.append((split, list(records), list(range(len(records)))))
    seed_cap = int(ns.seed or 0)  # the cap seed of the plain cache, so the source windows are the same rows
    ds = WindowDataset(splits, cfg, args.stride, cfg.max_tokens, seed_cap)
    n = ds.total
    picks = np.random.default_rng(args.seed + 1).integers(0, len(pool), size=n)
    print(f"{args.data_from} -> {args.data_to}: {n} source windows of {sum(len(r) for _, r, _ in splits)} stars, "
          f"{len(pool)} template windows; window {cfg.window} d, noise {args.noise}; loaded in {time.time() - t_start:.0f}s", flush=True)
    z = torch.zeros(n, enc.dim, dtype=torch.float16)
    cols = {k: torch.empty(n, dtype=torch.float32 if k == "start" else torch.int64) for k in ("split", "obj", "win", "start", "n_tokens")}
    gen = torch.Generator().manual_seed(args.seed)
    spread_src, spread_out, done, t0 = [], [], 0, time.time()
    loader = DataLoader(ds, args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=make_collate(spec))
    for i, batch in enumerate(loader):
        widx = batch["widx"]
        for k, v in cols.items():
            v[widx] = batch[k].to(v.dtype)
        ok = batch["n_tokens"] >= cfg.min_tokens
        if bool(ok.any()):
            tok = batch["tokens"]
            tok = Tokens(tok.values[ok], tok.positions[ok], tok.pad_mask[ok])
            tmpl = stack_templates(pool, picks[widx[ok].numpy()])
            zb, x_hat = translate_batch(enc, spec, tok, tmpl, table, asinh, args.noise, gen, dev)
            z[widx[ok]] = zb.cpu().half()
            # how much the curves vary inside a window, before and after (a flat prediction shows here)
            real_s, real_t = (~tok.pad_mask).float(), (~tmpl[2]).float()
            xs, xt = tok.values[..., 0].float(), x_hat.cpu()
            sd = lambda x, w: ((x**2 * w).sum(1) / w.sum(1) - ((x * w).sum(1) / w.sum(1)) ** 2).clamp_min(0).sqrt()
            spread_src.append(sd(xs, real_s)); spread_out.append(sd(xt, real_t))
        done += len(widx)
        if (i + 1) % 50 == 0:
            print(f"  {done} / {n} windows, {time.time() - t0:.0f}s", flush=True)
    assert done == n
    bounds, objects, ptr = {}, {}, {}
    for s, (split, records, idx) in enumerate(splits):
        off = ds.offsets[s]
        bounds[split] = [int(off[0]), int(off[-1] - off[0])]
        ptr[split] = torch.from_numpy(off.astype(np.int64))
        objects[split] = dict(
            label=torch.tensor([r.label for r in records], dtype=torch.int64),
            period=torch.tensor([float(r.period) if r.period is not None else float("nan") for r in records], dtype=torch.float32),
            superclass=[superclass(r) for r in records],
            index=torch.tensor(idx, dtype=torch.int64),
            fine=[fine_class(r) for r in records],
            gaia_id=[None if r.meta.get("id") is None else str(r.meta["id"]) for r in records],
        )
    valid = int((cols["n_tokens"] >= cfg.min_tokens).sum())
    s_src = float(torch.cat(spread_src).median()) if spread_src else float("nan")
    s_out = float(torch.cat(spread_out).median()) if spread_out else float("nan")
    info = dict(
        ckpt=str(args.ckpt), encoder_kind=enc.kind, dim=int(enc.dim), stride=float(args.stride), window=float(cfg.window),
        min_tokens=int(cfg.min_tokens), cap=int(cfg.max_tokens), frames=asdict(cfg),
        created=dict(encoder_step=meta.step, args=vars(args), seed=seed_cap),
        data=str(ns.data), surveys=None, bands=None, half=None, classes=list(data.classes),
        translate=dict(data_from=str(args.data_from), data_to=str(args.data_to), template_split=args.template_split,
                       n_template_windows=len(pool), noise=float(args.noise), seed=int(args.seed),
                       spread_source=s_src, spread_predicted=s_out),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(z=z, obj=cols["obj"].to(torch.int32), win=cols["win"].clamp(max=32767).to(torch.int16), start=cols["start"],
                    n_tokens=cols["n_tokens"].clamp(max=32767).to(torch.int16), splits=bounds, objects=objects, ptr=ptr, meta=info), out)
    dump_json(dict(info, counts=dict(objects={s: len(r) for s, r, _ in splits}, windows_total=n, windows_valid=valid,
                                     seconds=time.time() - t_start)), out.with_suffix(".json"))
    print(f"saved {out}: {n} windows ({valid} translated), {time.time() - t_start:.0f}s")
    print(f"  spread inside a window (model unit, median over windows): source {s_src:.3f}, predicted {s_out:.3f}")


if __name__ == "__main__":
    main()
