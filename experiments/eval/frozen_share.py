"""The frozen row of the few-label table: the class card (experiments.eval.card_class) of a frozen encoder,
with the probe fitted on the same share of the training stars that ``experiments.train --label-share`` uses
(``experiments.train.label_subset``: a seeded draw per class over the training records, in their order).

The latents are standardised with the statistics of every training window (no label is used for that). The
probe runs a fixed number of epochs and its LAST epoch is scored (``--select last``, the default here since
2027-01-02): no validation label is used, so a "1 % of the labels" row uses 1 % of the labels and nothing
else. Before that date the epoch was picked on the whole validation split (about 8,000 labelled stars); the
old behaviour is ``--select validation``. Only the stars the probe is fitted on change.

    python -m experiments.eval.frozen_share --run experiments/runs/NAME --shares 0.1 0.01 --seed 0
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch

from experiments.data import data_args_from, load_data
from experiments.eval import card_class
from experiments.eval.common_eval import write_json
from experiments.train import label_subset
from experiments.utils import resolve_old_path

PER_STAR = ("index", "records", "period", "logp", "superclass", "fine", "anom", "ids", "n_valid", "points", "first_start", "rows", "amp")


def subset_table(t: dict, sel: np.ndarray) -> dict:
    out = dict(t)
    for k in PER_STAR:
        v = t[k]
        out[k] = [v[i] for i in sel] if isinstance(v, list) else v[sel]
    out["features"] = {k: v[sel] for k, v in t["features"].items()}
    return out



def provenance(run_args: dict, cache_meta: dict, select: str = "last", epochs=None) -> dict:
    """What the table needs to know and cannot guess: which encoder the probe reads, and which stars are scored."""
    run_args = run_args if isinstance(run_args, dict) else vars(run_args)
    init = run_args.get("init_from")
    kind = "finetuned" if init else ("supervised" if run_args.get("supervised") else "pretrained")
    surveys = [Path(x).name.removesuffix("xPC") for x in str(run_args.get("data") or "").split("+") if x]
    return dict(
        encoder=kind,                                   # pretrained: frozen after label-free pretraining; finetuned / supervised: trained with labels, then frozen for this probe
        encoder_init_from=Path(init).parent.name if init else None,
        encoder_label_share=run_args.get("label_share"),
        split="test",                                   # macro_f1 and acc are on test stars
        select="last epoch" if select == "last" else "best epoch on validation",
        select_split=None if select == "last" else "validation",  # val_best: the probe's epoch is picked on the whole validation split
        probe_epochs=epochs,
        surveys=surveys,                                # the joined set: one row per star with the points of all these surveys
        window_days=cache_meta.get("window"), stride=cache_meta.get("stride"),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder with mae.pt, latents.pt and latents_test.pt")
    p.add_argument("--shares", type=float, nargs="+", default=[0.1, 0.01])
    p.add_argument("--seed", type=int, default=0, help="the seed of the draw (the --seed of the fine-tuning runs)")
    p.add_argument("--out", default="experiments/results/frozen_share")
    card_class.add_probe_args(p)
    p.set_defaults(select="last", epochs=40)  # the few-label rule: 40 passes over the labelled stars, the last one is scored
    args = p.parse_args(argv)
    run = Path(args.run)
    tabs, Z, labels = card_class.probe_inputs(str(run / "latents.pt"), str(run / "latents_test.pt"))
    # the training records in the order experiments.train sees them
    cache_meta = torch.load(run / "latents.pt", map_location="cpu", weights_only=False)["meta"]
    ckpt = torch.load(resolve_old_path(cache_meta["ckpt"]), map_location="cpu", weights_only=False)
    records = load_data(data_args_from(ckpt["args"], None), splits=("train",))["train"]
    pos = {id(r): i for i, r in enumerate(records)}
    full = tabs["train"]
    results = dict(run=str(run), seed=args.seed, **provenance(ckpt["args"], cache_meta, args.select, args.epochs), labels=labels,
                   n_train_records=len(records), n_train_table=len(full["fine"]), shares={})
    for share in args.shares:
        kept = np.array(sorted(pos[id(r)] for r in label_subset(records, share, args.seed)))
        sel = np.flatnonzero(np.isin(full["index"], kept))
        t = dict(tabs)
        t["train"] = subset_table(full, sel)
        print(f"share {share:g}: {len(kept)} of {len(records)} training stars drawn, {len(sel)} of them in the star table", flush=True)
        res = card_class.star_probe("class", t, Z, labels, args)
        results["shares"][f"{share:g}"] = dict(n_drawn=int(len(kept)), n_fitted=int(len(sel)), **res)
        for k, v in res.items():
            print(f"share {share:g} [{k}] {json.dumps(v['mean_std'])}", flush=True)
    write_json(Path(args.out) / f"{run.name}.json", results)
    print("wrote", Path(args.out) / f"{run.name}.json")


if __name__ == "__main__":
    main()
