"""Pretraining of the window encoder: the token-level JEPA (``--jepa``), or the
plain masked autoencoder without it.

Every window of a frame sequence is a sample. Part of its tokens are hidden
(``--mask-mode``, ``--mask-ratio``, ``--forecast-tail``; :mod:`experiments.masks`).
The JEPA predicts the latents of the hidden tokens (:mod:`experiments.jepa`); the
plain masked autoencoder (:class:`~src.RoMAEForPreTraining`) predicts
their magnitudes. ``--jepa-no-ema`` trains the JEPA on views of a window with
SIGReg and no EMA target (:func:`experiments.jepa.forward_views`). ``--star-weight``
adds the star-level LeJEPA term to it (:mod:`experiments.star`). ``--target-tied``
makes the target of a point a small network on the point's own values.
``--spectral-aux`` adds the cross-entropy of the spectral layer against the
catalogue period (a training target only).

The flags of a run come from a recipe file (``--recipe``,
:mod:`experiments.recipe`), and any flag on the command line beats the recipe.

A run resumes from ``last.pt`` in ``--out``. Model and data flags then come
from the checkpoint; only the flags in ``RUN_CONTROL`` are read from the
command line. ``--time-budget`` stops and saves. ``mae.pt`` and ``DONE``
appear when ``--steps`` is reached.

Validation, at step 0 and every ``--eval-every`` steps: the validation loss
with random points hidden and with stretches hidden, the linear class probe
and the log-period ridge (:func:`experiments.probes.probe`), and the time-shuffle
score. The hand-feature baseline probe runs once at the start.

This file reads top-down: flags, data, model, loop, validation, checkpoint,
and ``main`` at the end ties them together.

    python -m experiments.train --recipe experiments/recipes/enc_o3_ph.toml --out experiments/runs/NAME --wandb
    python -m experiments.train --data sim --n-sim 128 --steps 20 --width 48 \\
        --depth 1 --heads 2 --window 30 --min-tokens 4 --batch-size 8 \\
        --eval-every 10 --probe-train 64 --probe-val 32 --shuffle-objects 16 \\
        --device cpu --out /tmp/mae_smoke
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

# Set before torch starts CUDA. Without it the run can die of a fragmented GPU pool
# (enc_ls1, job 3638920: out of memory with 17 GB reserved but unused).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from src import RoMAEForPreTraining
from src.model import gen_mask
from src.spectral import spectral_aux_loss

from experiments.backbone import (
    Ladder,
    add_ladder_args,
    add_model_args,
    encoder_config,
    get_ladder,
    n_params,
    resolve_model_args,
    rope_geometry,
    rope_layouts,
)
from experiments.checkpoint import FrameEncoder, PooledEncoder, jepa_state, mae_state, save_atomic
from experiments.data import add_data_args, load_data, subset, survey_list
from experiments.jepa import TokenJEPA, forward_views
from experiments.masks import MASK_MODES, forecast_tail_mask, make_mask, phase_band_mask
from experiments.probes import baseline_probe, describe_probe, probe, shuffle_score
from experiments.recipe import apply_recipe, recipe_text
from experiments.tracking import StepTimer, Tracker, add_wandb_args, gpu_stats
from experiments.utils import JsonlLog, add_device_arg, cosine_schedule, dump_json, get_device, resolve_old_path, seed_all
from experiments.windows import TokenSpec, add_frame_args, err_stats, frame_config, frame_loader, fuse_frames

# ============================================================================================ flags

#: Arguments read from the command line even when resuming a checkpoint.
RUN_CONTROL = (
    "steps",
    "time_budget",
    "workers",
    "device",
    "eval_every",
    "ckpt_every",
    "log_every",
    "out",
    "no_resume",
    "no_eval_at_start",
    "probe_train",
    "probe_val",
    "val_objects",
    "shuffle_objects",
    "persistent_workers",
    "prefetch",
    "pin_memory",
    "wandb",
    "wandb_project",
    "wandb_entity",
    "wandb_name",
    "wandb_group",
    "wandb_tags",
)


#: Options of older code that this script no longer has, with the value that means "off". A checkpoint
#: saved with one of them switched on cannot be resumed here (use the tag ``pre-cleanup``).
REMOVED_OPTIONS = dict(
    bottleneck=False, encoder="transformer", target="obs", input="obs", phase_loss=0.0, fold_loss=0.0, dyn=0,
    cls_inv=0.0, cls_sig=0.0, attn_pool=0, abs_time=False, phasor=0, window_range=None, mask_ratio_range=None,
    loss_weight="none", query_extra=0, jepa_clean_target=False,
)  # fmt: skip


#: Flags that came after the first no-EMA runs, with the value that means "as before". A checkpoint without
#: them resumes with these values, whatever the command line or the recipe says now.
VIEW_OPTION_DEFAULTS = dict(view_keep_global=None, views_predict="all", views_thin=0, view_keep_thin=0.12, star_pool="mean")
#: The same for the tied target (``--target-tied``): a checkpoint without the flag resumes with it off.
#: ``--target-input``: a checkpoint from before the flag resumes with "values" (the whole value row).
TARGET_OPTION_DEFAULTS = dict(target_tied=False, target_input="values", target_norm=False, target_err="log", sig_group="batch", pred_hidden=False, target_alone=False, target_stop=False, target_chunk=False, mix_kernel=False, pred_norm="none", pred_cond="none",
                              freeze_encoder=False, pred_fresh=False, target_eps=1e-8)
#: The same for how the training stars are drawn: a checkpoint from before these flags resumes with them off.
DRAW_OPTION_DEFAULTS = dict(period_balance=0.0, extra_data=None, extra_share=0.25, windows=None, class_balance=0.0, supervised=False,
                            init_from=None, label_share=1.0)


def check_resumable(ckpt: dict) -> None:
    """Stop when ``ckpt`` was trained with an option this script no longer has."""
    saved = ckpt["args"]
    on = [k for k, off in REMOVED_OPTIONS.items() if saved.get(k, off) != off]
    if saved.get("mask_mode") == "mix":
        on.append("mask_mode=mix")
    if ckpt.get("kind") not in (None, "jepa"):
        on.append(f"kind={ckpt['kind']}")
    if on:
        raise SystemExit(f"this checkpoint uses options that moved to legacy/ ({', '.join(on)}); check out the tag pre-cleanup to resume it")


def add_train_args(parser) -> None:
    g = parser.add_argument_group("training")
    g.add_argument("--steps", type=int, default=50_000, help="optimizer steps")
    g.add_argument(
        "--batch-size", type=int, default=64, help="sequences (x n_frames windows)"
    )
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--wd", type=float, default=0.05)
    g.add_argument("--warmup", type=float, default=0.02, help="fraction of steps")
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--max-skip-streak", type=int, default=25,
                   help="consecutive non-finite steps that stop the run (see train_step)")
    g.add_argument("--mask-ratio", type=float, default=0.5)
    g.add_argument("--forecast-tail", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="forecast mode of the masked JEPA: every training window also hides ALL its tokens in the last H days, "
                        "H uniform in [LO, HI] per window, so the predictor must forecast past the context's end (the target encoder "
                        "sees the whole window, so targets and queries share one clock); the hidden count per row stays fixed")
    g.add_argument("--forecast-share", type=float, default=1.0, help="--forecast-tail: share of the windows that get a tail")
    g.add_argument("--phase-band", type=float, nargs=2, default=(0.1, 0.3), metavar=("LO", "HI"),
                   help="--mask-mode phaseband: width range, in cycles, of the hidden phase band (catalogue period, training only)")
    g.add_argument("--dec-width", type=int, default=192, help="MAE decoder width")
    g.add_argument("--dec-depth", type=int, default=2)
    g.add_argument("--dec-heads", type=int, default=3)
    g.add_argument(
        "--mask-mode",
        choices=MASK_MODES,
        default="random",
        help="what is hidden: random points, block = whole stretches of time "
        "(the pattern must be carried across a gap, which needs the period), "
        "blockplus = one stretch plus random points, phaseband = a band of phases",
    )
    g.add_argument(
        "--mask-blocks",
        type=int,
        nargs=2,
        default=(1, 6),
        metavar=("LO", "HI"),
        help="stretches per window (half of a 250 d window in one stretch is a "
        "125 d gap, in six about 20 d each)",
    )
    g.add_argument("--mask-block-pos", choices=("random", "last"), default="random",
                   help="where a hidden stretch sits: anywhere, or at the end of the input (a hidden last window)")  # fmt: skip
    g.add_argument("--mask-block-share", type=float, default=0.5,
                   help="blockplus: share of the hidden points that form the stretch (the rest are random points)")  # fmt: skip
    g.add_argument("--spectral", action="store_true", help="the spectral layer (a learned periodogram over the tokens) in the encoder")
    g.add_argument("--spectral-rel", type=float, default=5e-4, help="relative frequency step of its grid")
    g.add_argument("--spectral-channels", type=int, default=8)
    g.add_argument("--spectral-reader", type=int, default=32)
    g.add_argument("--spectral-depth", type=int, default=3)
    g.add_argument("--spectral-after", type=int, default=2, help="encoder block after which the layer runs")
    g.add_argument("--spectral-p", type=float, nargs=2, default=(0.02, 500.0), metavar=("PMIN", "PMAX"), help="period range of the grid, days")
    g.add_argument(
        "--spectral-aux",
        type=float,
        default=0.0,
        help="weight of the auxiliary cross-entropy of the layer's logits against the catalogue period's bin (target only); 0 = off",
    )
    g.add_argument("--phase-freq", choices=["soft", "peak", "local"], default="soft", help="how the phase rope reads the frequency off the spectral logits: the softmax expectation, the argmax bin, or the centroid within 5 bins of the argmax")
    g.add_argument("--phase-rope", type=int, default=0, help="the phase at the spectral layer's own frequency as a rotary axis of the decoder, this many harmonics (0 = off; needs --spectral)")
    g.add_argument("--jepa", action="store_true", help="token-level JEPA (experiments.jepa): predict the EMA target encoder's latents of the hidden tokens instead of their values")
    g.add_argument("--jepa-ema", type=float, default=0.996, help="target encoder momentum at the start")
    g.add_argument("--jepa-ema-end", type=float, default=1.0, help="momentum at the end (linear schedule)")
    g.add_argument("--jepa-loss", choices=["smoothl1", "mse"], default="smoothl1")
    g.add_argument("--jepa-use-context", action="store_true", help="use the context encoder downstream (default: the EMA target encoder)")
    g.add_argument("--jepa-recon-weight", type=float, default=0.0, help="hybrid loss: this weight times the MSE of a brightness head on the predictor's outputs")
    g.add_argument("--jepa-proj", type=int, default=0, help="alignment loss in a projection of this width (0 = the encoder space); the probes read the pre-projection latent")
    g.add_argument("--jepa-proj-hidden", type=int, default=256)
    # LeJEPA at the token level (experiments.jepa.forward_views): no EMA, SIGReg on the projected token latents,
    # 2 global + 4 local views per window with point and band dropout
    g.add_argument("--jepa-no-ema", action="store_true", help="one encoder for both sides, no EMA, SIGReg against collapse, multi-view training")
    g.add_argument("--sig-lambda", type=float, default=0.05, help="--jepa-no-ema: loss = (1 - lambda) prediction + lambda SIGReg (+ spectral aux)")
    g.add_argument("--sig-slices", type=int, default=1024, help="--jepa-no-ema: SIGReg random projections")
    g.add_argument("--views", type=int, nargs=2, default=(2, 4), metavar=("GLOBAL", "LOCAL"), help="--jepa-no-ema: views per window")
    g.add_argument("--view-keep", type=float, default=0.15, help="--jepa-no-ema: share of the window's tokens in each view")
    g.add_argument("--local-span", type=float, nargs=2, default=(30.0, 80.0), metavar=("LO", "HI"), help="--jepa-no-ema: local view length, days")
    g.add_argument("--band-drop", type=float, default=0.2, help="--jepa-no-ema: chance that a view drops one band")
    g.add_argument("--band-task", type=float, default=0.0,
                   help="--jepa-no-ema: chance that a local view is the whole window without one band (all points of the other "
                        "bands, none of that one). The question of the cross-survey card, asked in training")
    g.add_argument("--view-keep-global", type=float, default=None, help="--jepa-no-ema: keep rate of the global views (default: --view-keep)")
    g.add_argument("--views-predict", choices=["all", "local"], default="all",
                   help="--jepa-no-ema: which views predict the targets. local = only the local views; the global views then only give the targets")
    g.add_argument("--views-thin", type=int, default=0,
                   help="--star-weight: this many thin views per window (the whole window, few points). They only add rows to the star-level term; 0 = off")
    g.add_argument("--view-keep-thin", type=float, default=0.12, help="--views-thin: keep rate of the thin views")
    # the star-level LeJEPA term (experiments.star), added to the token-level loss of --jepa-no-ema
    g.add_argument("--star-weight", type=float, default=0.0, help="--jepa-no-ema: loss += this weight x (star invariance + --star-lambda x star SIGReg); 0 = off")
    g.add_argument("--star-lambda", type=float, default=0.02, help="--star-weight: weight of the star SIGReg inside the star term")
    g.add_argument("--star-proj", type=int, nargs="+", default=(2048, 2048, 512), metavar="WIDTH", help="--star-weight: layer widths of the star projector, the last one is its output")
    g.add_argument("--star-slices", type=int, default=1024, help="--star-weight: random directions of the star SIGReg")
    g.add_argument("--star-pool", choices=["mean", "cls"], default="mean",
                   help="--star-weight: the star vector of a view: the mean of its token latents, or the encoder's CLS output")
    g.add_argument("--target-tied", action="store_true",
                   help="--jepa-no-ema: the target of a point is a small network on the point's own values (magnitude, error), not an encoder output. "
                        "SIGReg is on these targets, and the prediction loss counts only the points the predicting view did not keep")
    g.add_argument("--target-input", choices=["values", "mag", "embed"], default="values",
                   help="--target-tied: what the target network reads. values: the whole value row (magnitude, error). "
                        "mag: only the magnitude, so the error (almost the same for every point of a star) cannot be in the target. "
                        "embed: no target network: the model's own input layer on the magnitude alone, then the projection head of the prediction")
    g.add_argument("--target-norm", action="store_true",
                   help="--target-tied: standardise the targets (mean 0, std 1) with the statistics of the batch, so the prediction loss cannot shrink them to one point")
    g.add_argument("--target-eps", type=float, default=1e-8,
                   help="--target-norm: the constant added to the batch variance of the targets before the division. 1e-8 let the "
                        "targets shrink to a constant when the run started badly (enc_ln4pa_union); 1e-30 makes the standardisation exact")
    g.add_argument("--sig-group", choices=["batch", "window"], default="batch",
                   help="--jepa-no-ema: what SIGReg compares. batch: all points of the batch, pooled. "
                        "window: the targets inside one window (one star), each window by itself")
    g.add_argument("--pred-norm", choices=["none", "window"], default="none",
                   help="--target-tied: how the prediction error is scaled. none: as it is. window: divided by the variance of the "
                        "window's own targets, so every star counts the same whatever its amplitude (for --norm asinh)")
    g.add_argument("--pred-cond", choices=["none", "mean"], default="none",
                   help="what the predictor's query tokens are told besides their position. mean: the mean of the view's encoder "
                        "outputs (one linear layer, zero at the start)")
    g.add_argument("--freeze-encoder", action="store_true",
                   help="with --jepa-init: only the predictor trains; the encoder, the projection and so the targets stay as loaded "
                        "(a test of the predictor alone: nothing can collapse)")
    g.add_argument("--pred-fresh", action="store_true",
                   help="with --jepa-init: the predictor is not copied and starts from random weights, also at the same size")
    g.add_argument("--pred-hidden", action="store_true",
                   help="--jepa-no-ema with encoder targets: the prediction loss counts a point only for the views that did not keep it "
                        "(the tied target always does this)")
    g.add_argument("--target-alone", action="store_true",
                   help="--jepa-no-ema with encoder targets: the target of a point is the encoder's output on that point alone "
                        "(its own sequence, no time, no error), so the target cannot hold the time")
    g.add_argument("--target-chunk", action="store_true",
                   help="--target-tied --target-input embed --views-predict local: the hidden points outside a local view's stretch get "
                        "a target made with their neighbours (the encoder on those points alone, then the projection head); the points "
                        "dropped inside the stretch keep the tied target. No gradient from the prediction loss into these targets")
    g.add_argument("--mix-kernel", action="store_true",
                   help="--target-tied --target-input embed --views-predict local: the input layer mixes each point's value embedding "
                        "with its neighbours in time and wavelength (src.model.KernelMix: four fixed time scales, a gate that starts "
                        "at 0 and stays within 0.5). The encoder mixes the points of its view, and the target of a hidden point is "
                        "the mix over the hidden points of that view. Not with --target-chunk")
    g.add_argument("--target-stop", action="store_true",
                   help="--jepa-no-ema: the prediction loss sends no gradient into the target (encoder targets or the tied target), "
                        "so it cannot turn the target into what the predictor is told or into what is easy to predict. "
                        "SIGReg still trains the target")
    g.add_argument("--target-err", choices=["log", "zero"], default="log",
                   help="--jepa-no-ema with encoder targets: zero = the targets come from one more encoder pass over the global views "
                        "without the error. The views that predict keep the error")
    g.add_argument("--jepa-init", default=None, help="warm start the JEPA encoder (and the target copy) from this masked-autoencoder mae.pt")
    g.add_argument("--eval-every", type=int, default=2500)
    g.add_argument("--ckpt-every", type=int, default=1000)
    g.add_argument("--log-every", type=int, default=100)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--persistent-workers", action="store_true")
    g.add_argument("--prefetch", type=int, default=2, help="batches per worker")
    g.add_argument("--pin-memory", action="store_true")
    g.add_argument("--extra-data", default=None, metavar="PATH",
                   help="a second training set in the PC_matches format (its train split), for example synthetic stars with exact "
                   "periods (experiments.make_synthetic). Only training draws from it; validation and the probes do not")
    g.add_argument("--extra-share", type=float, default=0.25, help="--extra-data: the share of the training draws that come from it")
    g.add_argument("--period-balance", type=float, default=0.0, metavar="CAP",
                   help="draw the training stars so that every range of log period is seen about equally often; no star is drawn "
                   "more than CAP times as often as the least drawn one (20 is a fair start). 0 = off: every star once per epoch")
    g.add_argument("--class-balance", type=float, default=0.0, metavar="CAP",
                   help="draw the training stars so that every class (superclass) is seen about equally often; no star is drawn more "
                   "than CAP times as often as the least drawn one. 0 = off. The labels only choose the draws; the model never gets one. "
                   "Not together with --period-balance")
    g.add_argument("--out", default="experiments/runs/mae")
    g.add_argument(
        "--no-resume", action="store_true", help="ignore an existing last.pt"
    )
    g.add_argument(
        "--time-budget", type=float, default=0.0, help="stop and checkpoint after s"
    )
    g.add_argument("--probe-train", type=int, default=4000, help="probe fit records")
    g.add_argument("--supervised", action="store_true", help="the supervised baseline: the encoder is trained with the class labels. "
                   "A linear head on the window's state (the same state every evaluation reads) and a cross-entropy loss on the whole "
                   "window; nothing is hidden and nothing is rebuilt. Not with --jepa. The head is saved in the checkpoint as cls_head")
    g.add_argument("--init-from", default=None, metavar="CKPT", help="fine-tuning (with --supervised): the model of this checkpoint (ours or a masked "
                   "autoencoder) is built and its weights are loaded, with its time ladder and its token statistics; the optimizer, the schedule "
                   "and the step count start new. The whole encoder is then trained with the class labels through the linear head of --supervised")
    g.add_argument("--label-share", type=float, default=1.0, help="with --supervised: train on this share of the training stars only (a seeded "
                   "draw per class, at least one star of every class). 1 = every star")
    g.add_argument("--probe-val", type=int, default=2000)
    g.add_argument("--val-objects", type=int, default=1000, help="for the val loss")
    g.add_argument("--shuffle-objects", type=int, default=512)
    g.add_argument(
        "--no-eval-at-start",
        action="store_true",
        help="skip the step-0 evaluation of the untrained encoder",
    )
    add_device_arg(g)


def build_parser() -> argparse.ArgumentParser:
    """Every flag of the training script (``--recipe`` is added by :func:`experiments.recipe.apply_recipe`)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser)
    add_frame_args(parser)
    add_ladder_args(parser)
    add_model_args(parser)
    add_train_args(parser)
    add_wandb_args(parser)
    return parser


def read_flags(argv=None) -> tuple[argparse.Namespace, dict | None, Callable]:
    """``(args, ckpt, fail)``. ``ckpt`` is ``last.pt`` of ``--out`` when the run resumes, else None. On a
    resume the checkpoint's flags replace the given ones, except the ``RUN_CONTROL`` flags. ``fail(message)``
    stops the script like a bad flag does."""
    parser = build_parser()
    args = apply_recipe(parser, argv)
    if args.star_weight > 0 and not (args.jepa and args.jepa_no_ema):
        parser.error("--star-weight needs --jepa --jepa-no-ema")
    if args.views_thin > 0 and args.star_weight <= 0:
        parser.error("--views-thin needs --star-weight > 0 (thin views only feed the star-level term)")
    if args.star_pool != "mean" and args.star_weight <= 0:
        parser.error("--star-pool cls needs --star-weight > 0")
    if args.target_tied and not (args.jepa and args.jepa_no_ema):
        parser.error("--target-tied needs --jepa --jepa-no-ema")
    if args.target_input != "values" and not args.target_tied:
        parser.error("--target-input mag needs --target-tied")
    if args.target_norm and not (args.target_tied or args.target_alone):
        parser.error("--target-norm needs --target-tied or --target-alone")
    if args.class_balance > 1 and args.period_balance > 1:
        parser.error("--class-balance and --period-balance cannot both be on")
    if args.supervised and not args.init_from and (args.jepa or args.spectral_aux > 0 or args.extra_data):
        parser.error("--supervised: not with --jepa, --spectral-aux or --extra-data (the class labels are its only target)")
    if args.init_from and (not args.supervised or args.extra_data):
        parser.error("--init-from needs --supervised and no --extra-data (fine-tuning: the class labels are the only target)")
    if not 0 < args.label_share <= 1 or (args.label_share < 1 and not args.supervised):
        parser.error("--label-share: a share in (0, 1], and only with --supervised")
    if args.sig_group != "batch" and not (args.jepa and args.jepa_no_ema):
        parser.error("--sig-group window needs --jepa --jepa-no-ema")
    if args.pred_norm != "none" and not args.target_tied:
        parser.error("--pred-norm window needs --target-tied")
    if args.pred_hidden and (args.target_tied or not (args.jepa and args.jepa_no_ema)):
        parser.error("--pred-hidden needs --jepa --jepa-no-ema and not --target-tied")
    if args.target_alone and (args.target_tied or args.target_err != "log" or not (args.jepa and args.jepa_no_ema)):
        parser.error("--target-alone needs --jepa --jepa-no-ema, not --target-tied and not --target-err zero")
    if args.target_chunk and not (args.target_tied and args.target_input == "embed" and args.views_predict == "local"
                                  and args.sig_group == "batch" and args.pred_norm == "none"):
        parser.error("--target-chunk needs --target-tied --target-input embed --views-predict local, and neither --sig-group nor --pred-norm window")
    if args.mix_kernel and not (args.jepa and args.jepa_no_ema and args.target_tied and args.target_input == "embed" and args.views_predict == "local"
                                and args.sig_group == "batch" and args.pred_norm == "none" and not args.target_chunk):
        parser.error("--mix-kernel needs --jepa --jepa-no-ema --target-tied --target-input embed --views-predict local, "
                     "neither --sig-group nor --pred-norm window, and not --target-chunk")
    if args.target_stop and not (args.jepa and args.jepa_no_ema):
        parser.error("--target-stop needs --jepa --jepa-no-ema")
    if args.target_err != "log" and (args.target_tied or not (args.jepa and args.jepa_no_ema)):
        parser.error("--target-err zero needs --jepa --jepa-no-ema and not --target-tied")
    if args.views_predict == "local" and args.views[1] < 1:
        parser.error("--views-predict local needs at least one local view (--views)")
    resolve_model_args(args)
    args.out = resolve_old_path(args.out)  # an old "project/runs/NAME" means "experiments/runs/NAME" now
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    ckpt = None
    if last.is_file() and not args.no_resume:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        check_resumable(ckpt)
        # flags of older code that this parser no longer has are set too, so they stay in args.json and in the checkpoint
        for k, v in ckpt["args"].items():
            if k not in RUN_CONTROL:
                setattr(args, k, v)
        args.recipe = ckpt["args"].get("recipe")  # the recipe of the run is the one it started with
        if "star_weight" not in ckpt["args"]:  # a run from before the star-level term: it stays off
            args.star_weight = 0.0
        for k, v in {**VIEW_OPTION_DEFAULTS, **TARGET_OPTION_DEFAULTS, **DRAW_OPTION_DEFAULTS}.items():  # a run from before these options: they stay off
            if k not in ckpt["args"]:
                setattr(args, k, v)
        if "surveys" not in ckpt["args"]:  # a run from before --surveys, or one that did not set it: every band
            args.surveys = None
        print(f"resuming {last} at step {ckpt['step']}")
    # --surveys is kept in args.json and in the checkpoint only when it is set
    args.surveys = survey_list(getattr(args, "surveys", None))
    if args.surveys is None:
        del args.surveys
    else:
        args.surveys = list(args.surveys)
    return args, ckpt, parser.error


# ============================================================================================= data


def build_tokens(args, ckpt, data, out: Path) -> tuple[Ladder, TokenSpec]:
    """The time ladder and the token spec: the checkpoint's on a resume, else measured on the train records."""
    if ckpt is not None:
        ladder = Ladder.from_dict(ckpt["ladder"])
        spec = TokenSpec.from_dict(ckpt["spec"])
    else:
        t0 = time.time()
        ladder = get_ladder(args, data["train"], out, rope_geometry(args))
        print(ladder.summary or "ladder reused", f"({time.time() - t0:.0f}s)")
        stats = None if args.no_err_channel else err_stats(data["train"])
        spec = TokenSpec(dict(band_wavelengths=data.wavelengths, time_scale=ladder.time_scale), stats, err_zero=args.err_input == "zero")
    return ladder, spec


def load_extra(args) -> list:
    """The train split of ``--extra-data`` (a set in the PC_matches format, for example synthetic stars),
    standardised like the main set. Only the train loader uses it."""
    if not args.extra_data:
        return []
    extra_args = argparse.Namespace(**{**vars(args), "data": args.extra_data, "classes": None, "max_rows": None})
    recs = load_data(extra_args, ("train",))["train"]
    print(f"extra training set {args.extra_data}: {len(recs)} records, {args.extra_share:.0%} of the draws")
    return recs


def build_loaders(args, data, cfg, spec, extra=()):
    """``(train loader, validation loader, train records kept, validation records kept)``. The train loader
    draws new windows of the TRAIN records every epoch. The validation loader holds one fixed window sequence
    of ``--val-objects`` VALIDATION records. "Kept" records are long enough to host a sequence.

    ``extra``: records of ``--extra-data``. They are put after the train records in the train loader only
    (``loader.dataset.records``); "train records kept" are still only real train records."""
    train, val = data["train"], data["validation"]
    n_main = len(train)
    loader = frame_loader(
        list(train) + list(extra),
        cfg,
        spec,
        args.batch_size,
        train=True,
        workers=args.workers,
        seed=args.seed,
        persistent=args.persistent_workers,
        prefetch=args.prefetch,
        pin_memory=args.pin_memory,
        period_balance=args.period_balance,
        class_balance=args.class_balance,
        n_main=n_main,
        extra_share=args.extra_share if extra else 0.0,
    )
    if loader.star_weights is not None:
        w = loader.star_weights
        is_extra = np.asarray(loader.dataset.indices) >= n_main
        if args.class_balance > 1:  # the share of the draws per class, before and after
            # dataset.records are the KEPT records, in the order of dataset.indices (and of w); indices are
            # positions in the input list, so they overrun records as soon as the span filter drops one.
            lab = np.asarray([str(r.meta.get("superclass_str", "?")) for r in loader.dataset.records], dtype=object)
            parts = [f"{c} {(lab == c).mean():.1%} -> {w[lab == c].sum() / w.sum():.1%}" for c in sorted(set(lab), key=lambda c: -(lab == c).sum())]
            print(f"class balance cap {args.class_balance:g}: share of the stars -> share of the draws: " + ", ".join(parts))
        print(f"weighted draws (period balance cap {args.period_balance:g}, {int(is_extra.sum())} extra stars with "
              f"{w[is_extra].sum() / w.sum():.1%} of the draws): weights from {w.min():.3f} to {w.max():.3f} (mean 1); "
              f"the most drawn 1 % of the stars get {np.sort(w)[-max(1, len(w) // 100):].sum() / w.sum():.1%} of the draws")  # fmt: skip
    train_kept = [train[i] for i in loader.dataset.indices if i < n_main]
    val_sub = subset(val, args.val_objects, args.seed)
    val_loader = frame_loader(val_sub, replace(cfg, windows=None), spec, args.batch_size, seed=args.seed)  # validation: the base window
    val_kept = [val_sub[i] for i in val_loader.dataset.indices]
    return loader, val_loader, train_kept, val_kept


# ============================================================================================ model


def build_model(args, ckpt, spec: TokenSpec, ladder: Ladder, fail: Callable) -> torch.nn.Module:
    """The model on the CPU: rebuilt from the checkpoint on a resume (weights are loaded later, in
    :func:`restore`), else a new :class:`TokenJEPA` (``--jepa``) or a plain masked autoencoder."""
    decoder = dict(
        d_model=args.dec_width,
        nhead=args.dec_heads,
        depth=args.dec_depth,
        attention=args.attention,
    )
    spectral_kw = dict(time_scale=ladder.time_scale, p_min=args.spectral_p[0], p_max=args.spectral_p[1], rel=args.spectral_rel,
                       channels=args.spectral_channels, reader=args.spectral_reader, depth=args.spectral_depth,
                       after_layer=args.spectral_after) if args.spectral else None  # fmt: skip
    if ckpt is not None and ckpt.get("kind") == "jepa":
        model = TokenJEPA.from_checkpoint(ckpt)
    elif ckpt is not None:
        model = RoMAEForPreTraining(**ckpt["mae"], **ckpt["backbone"])
    elif args.jepa:
        model = TokenJEPA(
            decoder=decoder, mask_ratio=args.mask_ratio, encoder=encoder_config(args), n_channels=spec.n_channels, n_axes=2,
            rope=rope_layouts(args, ladder), spectral=spectral_kw,
            ema=args.jepa_ema, ema_end=args.jepa_ema_end, loss=args.jepa_loss, use_target=not args.jepa_use_context, recon_weight=args.jepa_recon_weight,
            proj_dim=args.jepa_proj, proj_hidden=args.jepa_proj_hidden,
            phase_rope=args.phase_rope, phase_freq=args.phase_freq, no_ema=args.jepa_no_ema, sig_slices=args.sig_slices,
            **(dict(star_proj=args.star_proj, star_slices=args.star_slices, star_pool=args.star_pool) if args.star_weight > 0 else {}),
            **(dict(target_tied=True) if args.target_tied else {}),
            **(dict(target_input=args.target_input) if args.target_input != "values" else {}),
            **(dict(target_norm=True) if args.target_norm else {}),
            **(dict(target_eps=args.target_eps) if args.target_eps != 1e-8 else {}),
            **(dict(target_err=args.target_err) if args.target_err != "log" else {}),
            **(dict(sig_group=args.sig_group) if args.sig_group != "batch" else {}),
            **(dict(pred_hidden=True) if args.pred_hidden else {}),
            **(dict(target_alone=True) if args.target_alone else {}),
            **(dict(target_stop=True) if args.target_stop else {}),
            **(dict(target_chunk=True) if args.target_chunk else {}),
            **(dict(mix=dict(time_scale=ladder.time_scale)) if args.mix_kernel else {}),
            **(dict(pred_norm=args.pred_norm) if args.pred_norm != "none" else {}),
            **(dict(pred_cond=args.pred_cond) if args.pred_cond != "none" else {}),
        )  # fmt: skip
        if args.jepa_no_ema and (args.jepa_proj <= 0 or args.jepa_recon_weight > 0 or args.forecast_tail is not None):
            fail("--jepa-no-ema needs --jepa-proj > 0 and no reconstruction or forecast tail")
        if args.jepa_init:
            # args.jepa_init stays as given; an old "project/runs/..." value is read from experiments/runs
            model.init_from_mae(torch.load(resolve_old_path(args.jepa_init), map_location="cpu", weights_only=False),
                                **(dict(fresh_predictor=True) if args.pred_fresh else {}))
        if (args.freeze_encoder or args.pred_fresh) and not args.jepa_init:
            fail("--freeze-encoder and --pred-fresh need --jepa-init")
        if args.freeze_encoder:
            print(f"encoder frozen: {model.freeze_encoder():,} predictor weights train", flush=True)
    else:
        model = RoMAEForPreTraining(
            decoder=decoder,
            mask_ratio=args.mask_ratio,
            target_channels=1,
            encoder=encoder_config(args),
            n_channels=spec.n_channels,
            n_axes=2,
            rope=rope_layouts(args, ladder),
            spectral=spectral_kw,
            phase_rope=args.phase_rope,
            phase_freq=args.phase_freq,
        )
    if args.phase_rope and not args.spectral:
        fail("--phase-rope needs --spectral")
    return model


#: Flags that may differ between a fine-tuning run and the run of --init-from without a note in the log.
INIT_FREE = frozenset({"out", "recipe", "supervised", "init_from", "label_share", "steps", "lr", "warmup", "wd", "clip", "seed", "no_resume",
                       "time_budget", "wandb", "workers", "prefetch", "pin_memory", "persistent_workers", "eval_every", "save_every"})


def load_init(args) -> dict:
    """The checkpoint of ``--init-from``. Flags of this run that differ from the flags it was trained with are
    printed (the model is the checkpoint's; the windows and the data are this run's, so they should agree)."""
    init = torch.load(resolve_old_path(args.init_from), map_location="cpu", weights_only=False)
    check_resumable(init)
    saved, now = init["args"], vars(args)
    diff = [f"{k}: {saved[k]!r} -> {now[k]!r}" for k in sorted(saved) if k in now and k not in INIT_FREE and saved[k] != now[k]]
    print(f"fine-tuning from {args.init_from} (step {init.get('step')}, {'ours' if init.get('kind') == 'jepa' else 'masked autoencoder'})"
          + ("; flags that differ from its run: " + "; ".join(diff) if diff else "; every model and data flag agrees with its run"), flush=True)
    return init


def label_subset(records: list, share: float, seed: int) -> list:
    """``--label-share``: a seeded draw of ``share`` of the records of every class (at least one each), order kept."""
    rng = np.random.default_rng(seed)
    labels = np.asarray([int(r.label) for r in records])
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        keep.append(rng.choice(idx, max(1, int(round(share * len(idx)))), replace=False))
    return [records[i] for i in np.sort(np.concatenate(keep))]


def check_spectral_aux(args, spec: TokenSpec, fail: Callable) -> None:
    if args.spectral_aux > 0 and not args.spectral:
        fail("--spectral-aux needs --spectral")
    if args.spectral_aux > 0 and spec.err_stats is None:
        fail("--spectral-aux needs the error channel")


# ============================================================================================= loop


@dataclass
class Run:
    """Everything one training run holds. The functions below read it and update its counters."""

    args: argparse.Namespace
    out: Path
    dev: torch.device
    t_start: float  # wall-clock start, for --time-budget
    data: object  # experiments.data.Data
    cfg: object  # FrameConfig
    spec: TokenSpec
    ladder: Ladder
    recipe: str | None  # the recipe text, stored in the checkpoint
    model: torch.nn.Module
    encoder: FrameEncoder  # the model's pooled encoder, as the probes call it
    loader: object  # train windows
    val_loader: object  # validation windows
    val_kept: list  # validation records of val_loader
    probe_tr: list  # train records the probes are fitted on
    probe_va: list  # validation records the probes are scored on
    train_periods: torch.Tensor  # catalogue period per train record (a training target only)
    opt: torch.optim.Optimizer
    sched: LambdaLR
    tracker: Tracker
    log: JsonlLog
    amp: torch.autocast
    step: int = 0
    epoch: int = 0
    elapsed: float = 0.0  # training seconds so far, over all job links
    last_metrics: dict | None = None
    skipped: int = 0  # non-finite steps skipped over the whole run
    skipped_streak: int = 0  # consecutive ones right now (a real divergence, not one bad draw)
    aux_stats: dict = field(default_factory=lambda: {"spectral": []})  # per-step extra terms since the last evaluation
    cls_head: torch.nn.Module | None = None  # --supervised: the class head on the window's state
    train_labels: torch.Tensor | None = None  # --supervised: the class of every train record

    @property
    def aux(self) -> bool:
        """The spectral aux loss is on."""
        return self.args.spectral_aux > 0


def window_loss(run: Run, frames, mode=None, periods_rows=None) -> torch.Tensor:
    """The masked loss of one fused window batch. ``mode`` is the mask mode
    (default: the run's). With ``periods_rows`` (the catalogue period of
    every fused row) the spectral aux loss is added."""
    args, model, spec = run.args, run.model, run.spec
    values, positions, pad = fuse_frames(frames)
    mode = args.mask_mode if mode is None else mode
    mask = None  # None: the model draws random points at its own mask ratio (--mask-ratio)
    if mode == "phaseband":
        if periods_rows is None:
            raise ValueError("--mask-mode phaseband needs the period of every row (--spectral-aux on)")
        t_days_all = (positions[:, 0].float() - 1.0) * spec.tokenize["time_scale"]
        mask = phase_band_mask(t_days_all, pad, periods_rows.to(pad.device), args.mask_ratio, args.phase_band)
    elif mode != "random":
        mask = make_mask(
            positions[:, 0], pad, args.mask_ratio, mode, args.mask_blocks,
            position=args.mask_block_pos, block_share=args.mask_block_share,
        )  # fmt: skip
    if args.forecast_tail is not None and model.training:
        t_days_all = (positions[:, 0].float() - 1.0) * spec.tokenize["time_scale"]
        if mask is None:
            mask = gen_mask(args.mask_ratio, pad)
        mask, tail_share = forecast_tail_mask(mask, t_days_all, pad, args.window, args.forecast_tail, args.forecast_share)
        run.aux_stats.setdefault("forecast_tail_share", []).append(tail_share)
    loss = model(values, positions, pad, mask).loss
    if run.aux and periods_rows is not None:
        l_aux = spectral_aux_loss(model.spectral, periods_rows.to(run.dev))
        run.aux_stats["spectral"].append(float(l_aux))
        loss = loss + args.spectral_aux * l_aux
    return loss


def views_loss(run: Run, frames, periods_rows=None) -> torch.Tensor:
    """The loss of the no-EMA recipe (``--jepa-no-ema``): prediction between views plus SIGReg (plus spectral aux),
    plus the star-level term when ``--star-weight`` is on. ``--view-keep-global``, ``--views-predict``,
    ``--views-thin`` and ``--star-pool`` change the views and the star vector (:func:`experiments.jepa.forward_views`).
    With ``--target-tied`` the model has the tied target network, and ``forward_views`` uses it
    (``--target-input mag``: that network reads only the magnitude). The log then has ``lejepa_tied_within``."""
    args, aux_stats = run.args, run.aux_stats
    values_, positions_, pad_ = fuse_frames(frames)
    l_pred, l_sig, l_aux, st_, star = forward_views(
        run.model, values_, positions_, pad_, periods_rows.to(run.dev) if periods_rows is not None else None, args.views[0], args.views[1],
        args.view_keep, args.local_span, args.band_drop, args.window,
        keep_glob=args.view_keep_global, n_thin=args.views_thin, keep_thin=args.view_keep_thin, predict=args.views_predict, band_task=args.band_task)  # fmt: skip
    loss_t = (1 - args.sig_lambda) * l_pred + args.sig_lambda * l_sig
    if l_aux is not None and args.spectral_aux > 0:
        loss_t = loss_t + args.spectral_aux * l_aux
        aux_stats["spectral"].append(float(l_aux.detach()))
    aux_stats.setdefault("lejepa_pred", []).append(float(l_pred.detach()))
    aux_stats.setdefault("lejepa_sig", []).append(float(l_sig.detach()))
    for k_, v_ in st_.items():
        aux_stats.setdefault(f"lejepa_{k_}", []).append(v_)
    if star is not None:  # the token-level loss above is unchanged; the star-level term is added to it
        loss_t = loss_t + args.star_weight * (star["inv"] + args.star_lambda * star["sig"])
        aux_stats.setdefault("star_inv", []).append(float(star["inv"].detach()))
        aux_stats.setdefault("star_sig", []).append(float(star["sig"].detach()))
        for k_, v_ in star["stats"].items():
            aux_stats.setdefault(f"star_{k_}", []).append(v_)
    return loss_t


def supervised_loss(run: Run, frames, labels) -> torch.Tensor:
    """--supervised: cross entropy of the class head on the state of every whole window (the pooled state the
    evaluations read). ``labels``: the class of every row of the batch; a negative one is left out."""
    values, positions, pad = fuse_frames(frames)
    logits = run.cls_head(run.encoder.backbone(values, positions, pad).float())
    labels = labels.repeat(len(frames)).to(logits.device)
    known = labels >= 0
    run.aux_stats.setdefault("supervised_acc", []).append(float((logits.argmax(1) == labels)[known].float().mean()))
    return F.cross_entropy(logits[known], labels[known])


def train_step(run: Run, batch) -> torch.Tensor:
    """One optimizer step on one batch. Returns the loss."""
    args, model = run.args, run.model
    frames = [f.to(run.dev) for f in batch["frames"]]
    periods_rows = run.train_periods[batch["index"]].repeat(len(frames)) if run.aux else None
    with run.amp:
        if args.supervised:
            loss_t = supervised_loss(run, frames, run.train_labels[batch["index"]])
        elif args.jepa_no_ema:
            loss_t = views_loss(run, frames, periods_rows)
        else:
            loss_t = window_loss(run, frames, periods_rows=periods_rows)
    run.opt.zero_grad(set_to_none=True)
    loss_t.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(run.cls_head.parameters()) if run.cls_head is not None else []), args.clip)
    if math.isfinite(float(gnorm)):  # a non-finite one is printed and counted below, not averaged in
        run.aux_stats.setdefault("grad_norm", []).append(float(gnorm))
    # clip_grad_norm_ does not stop a non-finite gradient: its norm is then non-finite too and the
    # clipping scales every weight to NaN, which no later step can undo. So drop such a step instead:
    # one unlucky window draw costs one step, not the run. A real divergence keeps coming back, and
    # --max-skip-streak consecutive skips stop the run.
    if not (torch.isfinite(loss_t) and torch.isfinite(gnorm)):
        run.opt.zero_grad(set_to_none=True)
        run.skipped += 1
        run.skipped_streak += 1
        print(
            f"step {run.step}: non-finite loss {float(loss_t):g} / grad norm {float(gnorm):g}"
            f" on rows {batch['index'].tolist()[:8]}... - step skipped"
            f" ({run.skipped} so far, {run.skipped_streak} in a row)",
            flush=True,
        )
        if run.skipped_streak >= args.max_skip_streak:
            raise SystemExit(
                f"{run.skipped_streak} non-finite steps in a row at step {run.step}: this is a diverged"
                f" run, not one bad draw. last.pt holds the last finite weights."
            )
        run.sched.step()
        return loss_t
    run.skipped_streak = 0
    run.opt.step()
    run.sched.step()
    if isinstance(model, TokenJEPA):
        model.ema_update(run.step, args.steps)
        for k_, v_ in model.last_stats.items():
            run.aux_stats.setdefault(f"jepa_{k_}", []).append(v_)
    return loss_t


def log_train(run: Run, loss: float, rate: float, timer: StepTimer) -> None:
    """One ``train`` row: the mean loss since the last evaluation, the learning rate and the speed."""
    lr = run.sched.get_last_lr()[0]
    perf, gpu = timer.report(), gpu_stats(run.dev)
    timer.reset()
    aux = {k: float(np.mean(v)) for k, v in run.aux_stats.items() if v}
    tstd, r2 = next((v for k, v in aux.items() if k.endswith("tied_std")), None), next((v for k, v in aux.items() if k.endswith("pred_r2")), None)
    health = "" if tstd is None else f"  target std {tstd:.3f}  pred r2 {r2 if r2 is not None else float('nan'):+.3f}"
    print(
        f"step {run.step:6d}  loss {loss:.4f}  lr {lr:.2e}  {rate:.3f} s/step"
        f"  (data {perf['data_frac']:.0%}, gpu {gpu.get('gpu_util', float('nan')):.0f}%)" + health,
        flush=True,
    )
    # A falling loss does not show a collapse (enc_ln4pa_union: loss 5.6 -> 1.9 with constant targets). These two do.
    if tstd is not None and run.step >= 3000 and (tstd < 0.9 or (r2 is not None and r2 <= 0.0)):
        print(f"WARNING step {run.step}: the targets or the predictor look collapsed (target std {tstd:.3f}, should be 1; "
              f"pred r2 {r2 if r2 is not None else float('nan'):+.3f}, should be above 0). The loss does not show this.", flush=True)
    run.log.write(
        kind="train",
        step=run.step,
        loss=loss,
        lr=lr,
        s_per_step=rate,
        **perf,
        **gpu,
        **{k: float(np.mean(v)) for k, v in run.aux_stats.items() if v},  # the auxiliary terms so far in this eval interval
    )
    run.tracker.log(
        {
            "train/loss": loss,
            "train/lr": lr,
            "perf/s_per_step": rate,
            "perf/data_s": perf["data_s"],
            "perf/compute_s": perf["compute_s"],
            "perf/data_frac": perf["data_frac"],
            "perf/seq_per_s": run.args.batch_size / max(rate, 1e-9),
            **{f"sys/{k}": v for k, v in gpu.items()},
            **{f"train/{k}": float(np.mean(v)) for k, v in run.aux_stats.items() if k.startswith("star_") and v},
        },
        step=run.step,
    )


def train_loop(run: Run) -> None:
    """Train until ``--steps`` or until the time budget is used up. Every ``--log-every`` steps a train row,
    every ``--eval-every`` steps the validation (:func:`evaluate`), every ``--ckpt-every`` steps ``last.pt``."""
    args = run.args
    last = run.out / "last.pt"
    run.model.train()
    timer = StepTimer(run.dev)
    total, n_acc, t_last, t_run, stop = 0.0, 0, time.time(), time.time(), False
    while run.step < args.steps and not stop:
        torch.manual_seed(args.seed + run.epoch)  # fresh window draws every epoch
        timer.reset()
        for batch in run.loader:
            timer.got_batch()
            loss_t = train_step(run, batch)
            timer.done_step()
            run.step += 1
            l = loss_t.item()
            if math.isfinite(l):  # a skipped step must not make the reported mean NaN too
                total += l
                n_acc += 1
            if run.step % args.log_every == 0:
                now = time.time()
                rate, t_last = (now - t_last) / args.log_every, now
                log_train(run, total / max(n_acc, 1), rate, timer)
            if run.step % args.eval_every == 0 or run.step == args.steps:
                loss = total / max(n_acc, 1)
                total, n_acc = 0.0, 0
                run.elapsed, t_run = run.elapsed + time.time() - t_run, time.time()
                extra = {k: float(np.mean(v)) for k, v in run.aux_stats.items() if v}
                for v in run.aux_stats.values():
                    v.clear()
                run.last_metrics = evaluate(run, dict(loss=loss, **extra))
                t_run = time.time()
                timer.reset()
            budget = bool(args.time_budget) and (time.time() - run.t_start) > args.time_budget
            if run.step % args.ckpt_every == 0 or run.step == args.steps or budget:
                run.elapsed, t_run = run.elapsed + time.time() - t_run, time.time()
                save(run, last)
            if budget and run.step < args.steps:
                print(f"time budget reached at step {run.step}; checkpoint saved", flush=True)
                stop = True
                break
            if run.step >= args.steps:
                break
        else:
            run.epoch += 1


# ======================================================================================= validation


@torch.no_grad()
def validation_losses(run: Run) -> tuple[float, float]:
    """The loss on the validation windows, per row: with random points hidden (the same task in every run,
    so the number compares across runs) and with stretches hidden (the harder task)."""
    total, total_b, n = 0.0, 0.0, 0
    for batch in run.val_loader:
        frames = [f.to(run.dev) for f in batch["frames"]]
        with run.amp:
            loss = window_loss(run, frames, "random")
            loss_b = window_loss(run, frames, "block")
        rows = len(frames) * frames[0].values.shape[0]
        total += loss.item() * rows
        total_b += loss_b.item() * rows
        n += rows
    return total / max(n, 1), total_b / max(n, 1)


@torch.no_grad()
def target_fold_stats(run: Run, max_points: int = 200_000) -> dict:
    """The fold check of the tied target on the points of the validation records (:mod:`experiments.eval.target_fold`):
    ``fold_wrong`` (share of points decoded to the wrong brightness from their own target at noise 0.02),
    ``fold_wrong_n01`` (at noise 0.1), ``fold_miss`` and ``fold_turns`` (how often the target changes direction, summed
    over its numbers). Empty without a tied target. A logged number only: it draws from its own random numbers."""
    if not getattr(run.model, "target_tied", False) or not run.val_kept:
        return {}
    from experiments.data import norm_kwargs
    from experiments.eval.target_fold import fold_numbers

    rng = np.random.default_rng(run.args.seed)
    y = np.concatenate([np.asarray(r.y, dtype=np.float32).reshape(-1) for r in run.val_kept])
    y = y[rng.permutation(len(y))[:max_points]]
    f = fold_numbers(run.model, y, run.spec.n_channels, norm_kwargs(run.args), noises=(0.02, 0.1), rng=rng)
    return dict(fold_wrong=f["noise 0.02"]["wrong"], fold_wrong_n01=f["noise 0.1"]["wrong"], fold_miss=f["noise 0.02"]["miss"],
                fold_turns=int(sum(len(t) for t in f["turns"])))  # fmt: skip


def evaluate(run: Run, train_stats: dict) -> dict:
    """The periodic validation: the two validation losses, the class and period probes (fitted on train
    records, scored on validation records) and the time-shuffle score. Writes an ``eval`` row and returns it.
    ``train_stats`` are the training means since the last evaluation; they go into the same row."""
    args, model = run.args, run.model
    t0 = time.time()
    model.eval()
    v_loss, v_loss_block = validation_losses(run)
    pr = probe(
        run.encoder,
        run.probe_tr,
        run.probe_va,
        run.cfg,
        run.spec,
        args.batch_size,
        run.dev,
        len(run.data.classes),
        seed=args.seed,
    )
    sh = shuffle_score(
        run.encoder,
        run.val_kept,
        run.cfg,
        run.spec,
        run.dev,
        n=args.shuffle_objects,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    fold = target_fold_stats(run)
    model.train()
    m = dict(
        step=run.step,
        elapsed=run.elapsed,
        **train_stats,
        **fold,
        val_loss=v_loss,
        val_loss_block=v_loss_block,
        probe_acc=pr["acc"],
        probe_train_acc=pr["train_acc"],
        probe_macro_f1=pr["macro_f1"],
        probe_balanced_acc=pr["balanced_acc"],
        probe_majority_acc=pr["majority_acc"],
        logP_r2=pr["r2"],
        logP_r2_within=pr["r2_within"],
        logP_r2_by_superclass=pr["r2_by_superclass"],
        n_by_superclass=pr["n_by_superclass"],
        shuffle_score=sh,
        eval_seconds=time.time() - t0,
    )
    print(
        f"  eval @ {run.step}: val recon {v_loss:.4f} (stretches hidden {v_loss_block:.4f}) | {describe_probe(pr)} | "
        f"shuffle {sh:.3f} | {time.time() - t0:.0f}s"
        + (f" | fold: {fold['fold_wrong']:.1%} decoded wrong, {fold['fold_turns']} turns" if fold else ""),
        flush=True,
    )
    run.log.write(kind="eval", **m)
    run.tracker.log(
        {
            "val/loss": v_loss,
            "val/loss_block": v_loss_block,
            "val/probe_acc": pr["acc"],
            "val/probe_train_acc": pr["train_acc"],
            "val/probe_macro_f1": pr["macro_f1"],
            "val/probe_balanced_acc": pr["balanced_acc"],
            "val/probe_majority_acc": pr["majority_acc"],
            "val/logP_r2": pr["r2"],
            "val/logP_r2_within": pr["r2_within"],
            "val/logP_r2_by_superclass": pr["r2_by_superclass"],
            "val/shuffle_score": sh,
            "val/eval_seconds": time.time() - t0,
            **{f"val/{k}": v for k, v in fold.items()},
            **{f"train_mean/{k}": v for k, v in train_stats.items()},
        },
        step=run.step,
    )
    return m


def baseline(run: Run) -> None:
    """The hand-feature probe (no model), once at the start of a run: the bar the encoder's probe has to clear."""
    t0 = time.time()
    bl = baseline_probe(run.probe_tr, run.probe_va, run.data.wavelengths.keys(), len(run.data.classes))
    print(
        f"  hand-feature baseline (no model): {describe_probe(bl)} | "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    run.log.write(kind="baseline", step=run.step, **bl)
    run.tracker.summary(**{f"baseline_{k}": v for k, v in bl.items() if isinstance(v, (int, float))})


# ======================================================================================= checkpoint


def save(run: Run, path: Path, with_opt: bool = True) -> None:
    """Write the checkpoint (:mod:`experiments.checkpoint`) plus the run's counters, the wandb id and the recipe
    text. ``last.pt`` also holds the optimizer and the schedule, so the run can resume."""
    state_fn = jepa_state if isinstance(run.model, TokenJEPA) else mae_state
    state = state_fn(run.model, run.spec, run.cfg, run.ladder, run.data.classes, run.args, run.step, run.last_metrics)
    state.update(epoch=run.epoch, elapsed=run.elapsed, wandb_id=run.tracker.id, aux={})  # aux: always empty now; the key stays for old readers
    state.update(recipe=run.recipe)
    if run.cls_head is not None:
        state.update(cls_head=run.cls_head.state_dict())
    if with_opt:
        state.update(opt=run.opt.state_dict(), sched=run.sched.state_dict())
    save_atomic(state, path)


def restore(ckpt: dict, model, opt, sched) -> None:
    """Load the weights, the optimizer and the schedule of ``last.pt``."""
    model.load_state_dict(ckpt["state_dict"])
    opt.load_state_dict(ckpt["opt"])
    sched.load_state_dict(ckpt["sched"])


def finish(run: Run) -> None:
    """At ``--steps``: write ``mae.pt`` (no optimizer) and the ``DONE`` file."""
    out = run.out
    save(run, out / "mae.pt", with_opt=False)
    (out / "DONE").write_text(f"{run.step} steps, {run.elapsed / 3600:.2f} h\n")
    print(f"done: {run.step} steps in {run.elapsed / 3600:.2f} h; saved {out / 'mae.pt'}")
    if run.last_metrics:
        run.tracker.summary(**{k: v for k, v in run.last_metrics.items() if isinstance(v, (int, float))})


# ============================================================================================= main


def main(argv=None):
    # flags
    args, ckpt, fail = read_flags(argv)
    out = Path(args.out)
    seed_all(args.seed)
    dev = get_device(args)
    t_start = time.time()

    # data
    data = load_data(args)
    if args.label_share < 1:
        n_all = len(data["train"])
        data.splits["train"] = label_subset(data["train"], args.label_share, args.seed)
        print(f"--label-share {args.label_share:g}: {len(data['train'])} of {n_all} training stars are used")
    train, val = data["train"], data["validation"]
    print(
        f"{len(train)} train / {len(val)} val records, {len(data.classes)} classes, "
        f"loaded in {time.time() - t_start:.0f}s"
    )
    cfg = frame_config(args)
    # fine-tuning: a new run starts from the model, the ladder and the token statistics of --init-from (a resume reads last.pt as always)
    init = load_init(args) if (args.init_from and ckpt is None) else None
    ladder, spec = build_tokens(args, ckpt if ckpt is not None else init, data, out)
    dump_json(vars(args), out / "args.json")
    days = ladder.flat
    print(
        f"ladder: {ladder.n_rungs} distinct wavelengths from {days[0]:.4g} to "
        f"{days[-1]:.4g} d, {ladder.per_head} per head, {ladder.layers} layer "
        f"ladder(s) x {ladder.heads} head ladder(s), deal {ladder.deal}"
    )
    extra = load_extra(args)
    loader, val_loader, train_kept, val_kept = build_loaders(args, data, cfg, spec, extra)
    print(
        f"{len(train_kept)} train / {len(val_kept)} val sequences, "
        f"{len(loader)} steps per epoch of {cfg.n_frames} windows each, {cfg}, {dev}"
    )

    # model
    model = build_model(args, ckpt if ckpt is not None else init, spec, ladder, fail)
    if init is not None:
        model.load_state_dict(init["state_dict"])
    model = model.to(dev)
    sizes = dict(
        params_encoder=n_params(model.transformer) + n_params(model.projection),
        params_total=n_params(model),
    )
    check_spectral_aux(args, spec, fail)
    print(
        f"params: encoder {sizes['params_encoder'] / 1e6:.2f}M, "
        f"total {sizes['params_total'] / 1e6:.2f}M"
    )
    cls_head = None
    if args.supervised:  # the class head is not part of the model: a checkpoint loads like any masked autoencoder
        if isinstance(model, TokenJEPA) and not args.init_from:
            fail("--supervised: not with a JEPA checkpoint")
        cls_head = torch.nn.Linear(model.embed_dim, len(data.classes)).to(dev)
        if ckpt is not None:
            cls_head.load_state_dict(ckpt["cls_head"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + (list(cls_head.parameters()) if cls_head is not None else []),
                            lr=args.lr, weight_decay=args.wd)  # fmt: skip
    sched = LambdaLR(opt, cosine_schedule(args.steps, args.warmup))
    if ckpt is not None:
        restore(ckpt, model, opt, sched)

    # the run: everything the loop, the validation and the checkpoint need
    tracker = Tracker(
        args,
        config=dict(
            vars(args),
            **sizes,
            ladder_rungs=ladder.n_rungs,
            ladder_days=days,
            frames=str(cfg),
            n_train=len(train_kept),
            n_classes=len(data.classes),
        ),
        run_id=ckpt.get("wandb_id") if ckpt else None,
    )
    run = Run(
        args=args, out=out, dev=dev, t_start=t_start, data=data, cfg=cfg, spec=spec, ladder=ladder,
        recipe=ckpt.get("recipe") if ckpt else (recipe_text(args.recipe) if args.recipe else None),
        model=model, encoder=FrameEncoder(PooledEncoder(model)), loader=loader, val_loader=val_loader, val_kept=val_kept,
        probe_tr=subset(train_kept, args.probe_train, args.seed), probe_va=subset(val_kept, args.probe_val, args.seed),
        # the spectral aux loss needs the catalogue period of every training row (a training target only)
        train_periods=torch.tensor([float(r.period or float("nan")) for r in list(train) + list(extra)], dtype=torch.float64),
        opt=opt, sched=sched, tracker=tracker, log=JsonlLog(out / "log.jsonl"),
        amp=torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"),
        cls_head=cls_head,
        train_labels=torch.tensor([int(r.label) for r in train], dtype=torch.long) if args.supervised else None,
    )  # fmt: skip
    if ckpt is not None:
        run.step, run.epoch, run.elapsed = ckpt["step"], ckpt["epoch"], ckpt["elapsed"]
        run.last_metrics = ckpt.get("metrics")

    # validation at the start of a new run, then the loop
    if ckpt is None:
        baseline(run)
        if not args.no_eval_at_start:
            run.last_metrics = evaluate(run, dict(loss=float("nan")))
    train_loop(run)
    if run.step >= args.steps:
        finish(run)
    tracker.finish()


if __name__ == "__main__":
    main()
