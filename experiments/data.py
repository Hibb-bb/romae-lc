"""Records: loading the data, the splits, the class names, the data flags.

Records come from :func:`~src.load_pc` with the fine ``class_str`` label
(or from the toy simulator with ``--data sim``). Every record is standardised
per band. :class:`Data` holds the records of each split and the class
vocabulary that all splits share.

The catalogue period of a record is never a model input. It is a training
target (spectral aux loss, phase-band mask) and a probe target.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src import CLASSES, DEFAULT_SURVEYS, PC_BANDS, PC_SURVEYS, Record, load_pc, normalize, simulate, wavelengths_for


#: The folder that holds the PC_matches sets. On another machine: ``export PC_MATCHES=/path/to/PC_matches``.
PC_MATCHES = os.environ.get("PC_MATCHES", "/projects/bfrf/data/PC_matches").rstrip("/")
DATA_ROOT = f"{PC_MATCHES}/ZTFxPC"
#: One row per star seen by at least two of ZTF, ATLAS and ASAS-SN (the cross-survey evaluation).
MIN2_ROOT = f"{PC_MATCHES}/ZTF-ATLAS-ASASSN-min2"


LABEL_FIELD = "class_str"


@dataclass
class Data:
    """Per-band standardised records per split, the shared fine-class
    vocabulary (``record.label`` indexes it) and the tokenizer band table."""

    splits: dict[str, list[Record]]
    classes: tuple[str, ...]
    wavelengths: dict[int, float]

    def __getitem__(self, split: str) -> list[Record]:
        return self.splits[split]


def add_data_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("data")
    g.add_argument(
        "--data",
        default=DATA_ROOT,
        help="PC_matches sub-dataset directory, or 'sim' for the toy simulator",
    )
    g.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="keep only these class_str labels (default: every class)",
    )
    g.add_argument(
        "--surveys",
        nargs="+",
        default=None,
        metavar="SURVEY",
        help="keep only the bands of these surveys (ZTF, ATLAS, ASASSN); 'all' or not set = every band of the dataset. "
        "Band ids do not change. A star with too few points left is dropped",
    )
    g.add_argument("--max-rows", type=int, default=None, help="cap rows per split")
    g.add_argument("--min-points", type=int, default=8, help="drop shorter records")
    g.add_argument(
        "--norm-days",
        type=float,
        default=None,
        help="normalise every star with the median and scatter of its FIRST this many days only "
        "(per band), so nothing later leaks into the statistics; default: the whole light curve",
    )
    g.add_argument(
        "--norm",
        default="standard",
        choices=("standard", "asinh"),
        help="how every band of a star is scaled. standard: (y - median) / scatter, so every star has scatter 1 and "
        "its amplitude is gone. asinh: asinh((y - median) / --norm-soft): the median goes, the amplitude stays",
    )
    g.add_argument("--norm-soft", type=float, default=0.05, help="--norm asinh: the turning point, in magnitudes")
    g.add_argument("--n-sim", type=int, default=256, help="--data sim: stars")
    g.add_argument("--seed", type=int, default=0)


def class_vocabulary(root: str, field: str = LABEL_FIELD) -> tuple[str, ...]:
    """Sorted ``class_str`` values over every split: one vocabulary shared by
    train, validation and test."""
    import datasets

    dd = datasets.load_from_disk(root)
    vocab: set[str] = set()
    for split in dd:
        vocab |= set(dd[split][field])
    return tuple(sorted(vocab))


def superclass(record: Record) -> str:
    return str(record.meta.get("superclass_str", "?"))


def fine_class(record: Record) -> str:
    return str(record.meta.get("class_str", "?"))


#: Fine classes kept out of the class probe (decision of 2026-09-26): they are
#: anomaly classes (Blazhko modulation, O'Connell-effect eclipsing binaries),
#: the kind of object the anomaly scores are meant to find, so a classifier
#: must not be trained to name them. Their periods still count in every
#: period metric and they stay in the training data.
#:
#: This names a FINE LABEL, not an anomaly as such. The PC sets of 2026-12
#: label an anomaly with its parent class and mark it with ``anom_flag``
#: instead, and those stars are kept in the class probe and the card
#: (decision of 2026-12-09): the label they carry is one of the 13 scored
#: classes, so the classifier is not being taught an anomaly's own name.
#: Use :func:`is_anomaly` to find them -- for an anomaly score, or to leave
#: them out on purpose, as ``classify_rf --exclude-anomaly`` does.
ANOMALY_CLASSES = ("RRab-Blazhko", "RRc-Blazhko", "EW/EB-OC")


def is_anomaly(record: Record) -> bool:
    """True for an anomaly star, however its set spells it.

    The PC sets of 2026-12 and later carry a boolean ``anom_flag`` column and give the star the label of
    its parent class (a Blazhko RRab is ``RRAB``), so :data:`ANOMALY_CLASSES` matches nothing in them and
    a name test silently keeps every anomaly. The earlier sets have no flag and spell the anomaly in
    ``class_str``. Either mark counts, so one test serves both and a mixed set as well."""
    return bool(record.meta.get("anom_flag", False)) or fine_class(record) in ANOMALY_CLASSES


def survey_list(value) -> tuple[str, ...] | None:
    """The ``--surveys`` value as a tuple of survey names in the order of ``PC_SURVEYS``.
    None, an empty list and ``all`` mean "not set" (every band) and give None."""
    if value is None or isinstance(value, str) and value == "all":
        return None
    names = [value] if isinstance(value, str) else [str(v) for v in value]
    if not names or names == ["all"]:
        return None
    bad = sorted(set(names) - set(PC_SURVEYS))
    if bad:
        raise ValueError(f"unknown surveys {bad}; known: {', '.join(PC_SURVEYS)}")
    return tuple(s for s in PC_SURVEYS if s in names)


def norm_kwargs(args) -> dict:
    """The scaling arguments of :func:`src.normalize` for a run's data arguments (a Namespace or a
    checkpoint's saved dict). A run from before ``--norm`` has no entry: the standard scaling."""
    get = args.get if isinstance(args, dict) else lambda k, d=None: getattr(args, k, d)
    kind = get("norm", None) or "standard"
    if kind == "standard":
        return {}
    if kind == "asinh":
        return dict(scale="asinh", soft=float(get("norm_soft", None) or 0.05))
    raise ValueError(f"--norm must be standard or asinh, got {kind!r}")


def load_data(args, splits: Sequence[str] = ("train", "validation")) -> Data:
    """Load and standardise the requested splits (see :class:`Data`)."""
    surveys = survey_list(getattr(args, "surveys", None))
    if args.data == "sim":
        if surveys:
            raise ValueError("--surveys does not work with --data sim")
        records = simulate(args.n_sim, seed=args.seed)
        for r in records:
            r.meta["class_str"] = r.meta["superclass_str"] = CLASSES[r.label]
        order = np.random.default_rng(args.seed).permutation(len(records))
        n_val = max(1, len(records) // 5)
        parts = {
            "validation": order[:n_val],
            "test": order[n_val : 2 * n_val],
            "train": order[2 * n_val :],
        }
        nd = getattr(args, "norm_days", None)
        out = {s: [normalize(records[i], ref_days=nd, **norm_kwargs(args)) for i in parts[s]] for s in splits}
        wl = {i: s.wavelength_nm for i, s in enumerate(DEFAULT_SURVEYS)}
        return Data(out, CLASSES, wl)
    classes = class_vocabulary(args.data)
    keep = None if not args.classes else set(args.classes)
    if keep and not keep <= set(classes):
        raise ValueError(f"unknown classes {sorted(keep - set(classes))}")
    out = {}
    for split in splits:
        recs = load_pc(
            args.data,
            split,
            label_field=LABEL_FIELD,
            classes=classes,
            max_rows=args.max_rows,
            min_points=args.min_points,
            surveys=surveys,
        )
        if keep:
            recs = [r for r in recs if classes[r.label] in keep]
        out[split] = [normalize(r, ref_days=getattr(args, "norm_days", None), **norm_kwargs(args)) for r in recs]
    return Data(out, classes, wavelengths_for(PC_BANDS))


DATA_KEYS = ("data", "classes", "max_rows", "min_points", "n_sim", "seed", "norm_days", "surveys", "norm", "norm_soft")


def data_args_from(saved: dict, overrides=None) -> argparse.Namespace:
    """The data arguments a checkpoint was trained with, with any non-None
    attribute of ``overrides`` (a Namespace) taking precedence.

    ``surveys`` is in a checkpoint only when the run set it. A checkpoint
    without it gives None, which means every band. To override a saved
    survey list with "every band", pass ``surveys=["all"]``."""
    ns = argparse.Namespace(**{k: saved.get(k) for k in DATA_KEYS})
    for k in DATA_KEYS:
        v = getattr(overrides, k, None) if overrides is not None else None
        if v is not None:
            setattr(ns, k, v)
    return ns


def subset(records: Sequence, n: int | None, seed: int = 0) -> list:
    """A seeded random subset of at most ``n`` records (order kept)."""
    if n is None or n >= len(records):
        return list(records)
    idx = np.sort(np.random.default_rng(seed).choice(len(records), n, replace=False))
    return [records[i] for i in idx]
