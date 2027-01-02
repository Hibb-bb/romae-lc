"""One flat table of every result number, with its labels, from the JSON files the cards write.

    python -m experiments.eval.collect --machine delta --runs /path/to/runs
    python -m experiments.eval.collect --merge            # join the tables of all machines

One row is one number. The columns say what the number is (task, metric, value), what made it (run,
method, steps, seed, training surveys) and how it was scored (survey, split, window, read-out, where the
read-out was fitted, which stars). ``COLUMNS`` below is the contract: the paper tables and the results
page read this table and nothing else.

Each machine writes its own file, ``experiments/tables/<machine>.csv``, so two machines never edit the
same file. ``--merge`` joins them into ``all.csv`` and ``all.js`` (the same rows as a script a web page
can load from disk).

A file that is not understood is listed at the end and in ``<machine>.skipped.txt``. Nothing is dropped
in silence. A label that had to be taken from a file name, or from the run's default, is named in the
``note`` column.
"""
from __future__ import annotations

import argparse, fnmatch, csv, json, re, time
from pathlib import Path

COLUMNS = [
    ("run", "folder name of the trained model"),
    ("method", "Ours / RoMAE / RoMAE + Period Loss / Supervised, from the run's settings; empty if unknown"),
    ("finetuned", "1 if the run started from another checkpoint and was trained on with labels"),
    ("recipe", "recipe file of the run, without the folder"),
    ("steps", "training steps of the checkpoint that was scored"),
    ("seed", "pretraining seed"),
    ("train_surveys", "surveys the model was trained on, joined with +"),
    ("split_version", "new / old / unknown: which split of the stars the data folder holds. Never mix old and new"),
    ("group", "folder of the result file under results/ (windows, matched, linear, ...), or test_card"),
    ("card", "kind of file: readout, pair_errors, pair_period, test_card, few_label, forecast, frozen_share, head_score, target_fold"),
    ("task", "class, period, forecast:<task>, phase, retrieval, cost, fold"),
    ("metric", "macro_f1, acc, rec10 (period within 10 %), r2, within_2, explained, ..."),
    ("value", "the number"),
    ("std", "spread over the seeds or draws of the read-out (not over pretraining seeds)"),
    ("lo", "lower end of the 95 % range, when the file has one"),
    ("hi", "upper end of the 95 % range"),
    ("n_repeat", "how many read-out seeds or draws are behind value and std"),
    ("survey", "survey whose light curves were scored"),
    ("split", "validation or test: the stars that were scored"),
    ("window_days", "window length in days used to encode the light curves"),
    ("readout", "mlp, linear, peak (period layer, nothing fitted), logistic, centroid, decoder, own head (the run's trained class head), none"),
    ("pool", "how windows are pooled in the read-out (mean, attn, ...)"),
    ("fit_surveys", "surveys the read-out was fitted on, joined with +"),
    ("fit_kind", "own (fitted on the scored surveys), joined (they are some of the fit surveys), strict (none of them is in the fit), mixed"),
    ("stars", "all, or common (only stars that are in every compared survey)"),
    ("subset", "part of the stars or points: a class, a group of classes, labels per class, a time bin, a baseline"),
    ("n", "number of stars or points scored"),
    ("paper", "does the run belong to the paper: main, few_label, variant, tuning, or history (older recipes; hide these by default). Set by experiments/tables/paper_runs.json when the tables are joined"),
    ("smoke", "1 if the file comes from a small trial run (a cut-down data set); hide these by default"),
    ("commit", "code commit that wrote the file"),
    ("machine", "machine the file was collected on"),
    ("file", "result file, relative to the folder that was scanned"),
    ("mtime", "when the file was written, UTC"),
    ("note", "labels that were not in the file and were taken from its name or from the run's defaults"),
]
NAMES = [c for c, _ in COLUMNS]
KEY = ["run", "steps", "group", "card", "task", "metric", "survey", "split", "window_days", "readout", "pool",
       "fit_surveys", "stars", "subset", "file"]
NEW_SPLIT = ("PC_matches_v2", "StarEmbed-shared/data/PC_matches", "StarEmbed/data/PC_matches")
OLD_SPLIT = ("/projects/bfrf/data/PC_matches/",)


# ---------------------------------------------------------------- small helpers
def surveys_of(data) -> str:
    """``.../ZTFxPC+.../CSSxPC`` -> ``ZTF+CSS``. Empty for nothing."""
    if not data:
        return ""
    out = []
    for part in str(data).split("+"):
        name = Path(part.rstrip("/")).name
        out.append(name[:-3] if name.endswith("xPC") else name)
    return "+".join(out)


def split_version(data) -> str:
    s = str(data or "")
    if not s:
        return "unknown"
    if any(k in s for k in NEW_SPLIT):
        return "new"
    if any(k in s + "/" for k in OLD_SPLIT):
        return "old"
    return "unknown"


def run_of_ckpt(ckpt) -> str:
    return Path(str(ckpt)).parent.name if ckpt else ""


def num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


class Runs:
    """What each run folder says about itself (args.json, test_card.json, latents.json)."""

    def __init__(self, roots):
        self.roots = [Path(r) for r in roots]
        self.cache = {}

    def get(self, run: str) -> dict:
        if run in self.cache:
            return self.cache[run]
        info = {}
        for root in self.roots:
            d = root / run
            args = load(d / "args.json") if (d / "args.json").exists() else None
            if args is None:
                continue
            card = load(d / "test_card.json") if (d / "test_card.json").exists() else None
            lat = load(d / "latents.json") if (d / "latents.json").exists() else None
            step = (card or {}).get("step") or ((lat or {}).get("created") or {}).get("encoder_step")
            if args.get("supervised"):
                method = "Supervised"
            elif args.get("jepa"):
                method = "Ours"
            elif (args.get("spectral_aux") or 0) > 0:
                method = "RoMAE + Period Loss"
            else:
                method = "RoMAE"
            if args.get("init_from"):  # trained on with labels, from another run's checkpoint
                parent = run_of_ckpt(args["init_from"])
                pm = self.get(parent).get("method") if parent != run else None
                method = f"{pm}, fine-tuned" if pm else f"fine-tuned from {parent}"
            info = dict(
                method=method, finetuned=1 if args.get("init_from") else 0,
                recipe=Path(str(args.get("recipe") or "")).name, steps=step if step is not None else args.get("steps"),
                steps_from="" if step is not None else STEPS_NOTE,
                seed=args.get("seed"), train_surveys=surveys_of(args.get("data")), window=args.get("window"),
                data=args.get("data"), latents_data=(lat or {}).get("data"), latents_window=(lat or {}).get("window"))
            break
        self.cache[run] = info
        return info


def base_row(runs: Runs, run: str, notes: list) -> dict:
    info = runs.get(run)
    if not info:
        notes.append("run folder not found: method, steps, seed and training surveys are unknown")
        return dict(run=run)
    if info.get("steps_from"):
        notes.append(info["steps_from"])
    return dict(run=run, method=info["method"], finetuned=info["finetuned"], recipe=info["recipe"], steps=info["steps"],
                seed=info["seed"], train_surveys=info["train_surveys"])


STEPS_NOTE = "steps from the run's settings, not from the checkpoint"


def _steps_from_file(base: dict, notes: list, step):
    """The result file names the step of the checkpoint it scored: that beats the run's settings."""
    if step is not None:
        base["steps"] = step
        if STEPS_NOTE in notes:
            notes.remove(STEPS_NOTE)


def mean_std_rows(block: dict):
    """``{"mean_std": {metric: [mean, std]}, "seeds": [...]}`` -> (metric, value, std, n_repeat)."""
    reps = len(block.get("seeds") or []) or None
    for metric, pair in (block.get("mean_std") or {}).items():
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and num(pair[0]) is not None:
            yield metric, pair[0], pair[1], reps


# ---------------------------------------------------------------- one parser per kind of file
def parse_readout(d, runs, ctx):
    """experiments.eval.card_xsurvey: a read-out fitted on some caches and scored on one."""
    score, fits = d["score"], d.get("fit") or []
    run = run_of_ckpt(score.get("ckpt"))
    notes = []
    base = base_row(runs, run, notes)
    stem = Path(str(score.get("path") or "")).stem
    survey = surveys_of(score.get("data")) if score.get("surveys") in (None, "all") else str(score.get("surveys"))
    fit_surveys = "+".join(surveys_of(f.get("data")) if f.get("surveys") in (None, "all") else str(f.get("surveys")) for f in fits)
    fit_set = set(fit_surveys.split("+")) if fit_surveys else set()
    scored = set(survey.split("+")) if survey else set()  # a scored set can hold several surveys
    fit_kind = "own" if fit_set == scored else ("joined" if scored <= fit_set else ("strict" if not (scored & fit_set) else "mixed"))
    window = score.get("window")
    if window is None:
        m = re.search(r"_w(\d+)(?:_|$)", stem)
        if m:
            window = float(m.group(1))
            notes.append("window from the file name")
        else:
            window = runs.get(run).get("window")
            notes.append("window is the run's default, not read from the file")
    _steps_from_file(base, notes, score.get("step"))
    subset = ""
    m = re.match(r"latents(?:_v\d+)?_(.+)", stem)
    tag = m.group(1) if m else stem
    if "-as-" in tag:
        subset = "translated: " + re.sub(r"_(w\d+|rows\d+)$", "", tag)
    smoke = 1 if re.search(r"rows\d+", stem + " " + str(d.get("name"))) else 0
    n = d.get("n") or {}
    common = any(k.startswith("test_not_in:") for k in n)
    probe = d.get("probe") or {}
    readout = probe.get("kind") or "mlp"
    shared = dict(base, survey=survey, split=d.get("score_split"), window_days=window, readout=readout, fit_surveys=fit_surveys,
                  fit_kind=fit_kind, stars="common" if common else "all", subset=subset, smoke=smoke, commit=d.get("commit"),
                  split_version=split_version(score.get("data")), card="readout")
    for key, task in (("class", "class"), ("logp", "period")):
        n_task = ((n.get("probe_stars") or {}).get(key) or {}).get("test", n.get("test_used"))
        for pool, block in (d.get(key) or {}).items():
            if not isinstance(block, dict):
                continue
            for metric, value, std, reps in mean_std_rows(block):
                yield dict(shared, task=task, metric=metric, value=value, std=std, n_repeat=reps, pool=pool, n=n_task, note="; ".join(notes))
    ret = d.get("retrieval")
    if isinstance(ret, dict):
        for space in ("raw", "standardised"):
            for way, block in (ret.get(space) or {}).items():
                for metric, value in block.items():
                    if num(value) is not None:
                        yield dict(shared, task="retrieval", metric=metric, value=value, readout="none", pool="",
                                   subset=f"{space}, {way}", n=ret.get("n"), note="; ".join(notes))


def _run_split_from_name(name: str):
    m = re.match(r"(.+?)_(validation|test)_", Path(name).name)
    run, split = (m.group(1), m.group(2)) if m else (Path(name).stem, "")
    return re.sub(r"_rows\d+$", "", run), split  # a trial run on a cut-down data set keeps the run's name


def parse_pair_errors(d, runs, ctx):
    """experiments.eval.matched, the errors report: the same stars in two surveys, read-out own and strict."""
    run, split = _run_split_from_name((d.get("files") or {}).get("a") or ctx["file"])
    notes = ["run and split from the file name", "window is the run's default, not read from the file"]
    base = base_row(runs, run, notes)
    info = runs.get(run)
    shared = dict(base, split=split, window_days=info.get("window"), readout="mlp", stars="common", card="pair_errors",
                  commit=d.get("commit"), split_version="unknown", smoke=1 if "rows" in ctx["file"] else 0)
    who = {"a": (d["a"], "own"), "b": (d["b"], "own"), "a_strict": (d["a"], "strict"), "b_strict": (d["b"], "strict")}
    for key, task in (("class", "class"), ("period", "period")):
        blk = d.get(key) or {}
        for side, scores in (blk.get("scores") or {}).items():
            survey, kind = who.get(side, (side, ""))
            for metric, value in scores.items():
                if num(value) is not None:
                    yield dict(shared, task=task, metric="rec10" if metric == "within" else metric, value=value, n_repeat=blk.get("seeds"),
                               survey=survey, fit_kind=kind, fit_surveys=survey if kind == "own" else f"without {survey}",
                               subset=f"pair {d['a']}-{d['b']}", n=blk.get("n_stars"), note="; ".join(notes))
        for cost, c in (blk.get("costs") or {}).items():
            for metric, value in c.items():
                if num(value) is None:
                    continue
                rng = c.get(metric + "_95") or [None, None]
                yield dict(shared, task="cost", metric=f"{task}:{'rec10' if metric == 'within' else metric}", value=value, lo=rng[0], hi=rng[1],
                           survey=f"{d['a']}|{d['b']}", subset=f"{cost} ({c.get('of')})", n=blk.get("n_stars"), note="; ".join(notes))


def parse_pair_period(d, runs, ctx):
    """experiments.eval.matched, the period report: the peak of the period layer in two surveys."""
    run = run_of_ckpt(d.get("ckpt"))
    notes = ["window is the run's default, not read from the file"]
    base = base_row(runs, run, notes)
    _steps_from_file(base, notes, d.get("step"))
    data = d.get("data") or {}
    shared = dict(base, split=d.get("split"), window_days=runs.get(run).get("window"), readout="peak", fit_kind="", stars="common",
                  card="pair_period", commit=d.get("commit"), split_version=split_version(data.get("a")),
                  smoke=1 if "rows" in ctx["file"] else 0, task="period")
    blocks = [("", d.get("all") or {})] + [(f"superclass {k}", v) for k, v in (d.get("by_superclass") or {}).items()]
    for subset, blk in blocks:
        tol = blk.get("tolerances") or []
        for key, survey in (("a_vs_catalogue", d["a"]), ("b_vs_catalogue", d["b"]), ("a_vs_b", f"{d['a']}|{d['b']}")):
            for kind, vals in (blk.get(key) or {}).items():
                for t, v in zip(tol, vals):
                    pct = f"{t * 100:g}"
                    metric = (f"peak_{pct}_{kind}" if key != "a_vs_b" else f"agree_{pct}_{kind}")
                    yield dict(shared, metric=metric, value=v, survey=survey, subset=(subset + f" pair {d['a']}-{d['b']}").strip(),
                               n=blk.get("n_both"), note="; ".join(notes))


def _forecast_rows(task_name: str, blk: dict):
    """One forecast task of card_forecast: every method, all points and the time bins."""
    for method, per in blk.items():
        if not (isinstance(per, dict) and isinstance(per.get("all"), dict)):
            continue
        for part, vals in per.items():
            if not isinstance(vals, dict):
                continue
            for metric in ("within_2", "within_1", "explained", "median_abs_z", "mae_ratio"):
                if num(vals.get(metric)) is not None:
                    yield dict(task=f"forecast:{task_name}", metric=metric, value=vals[metric], n=vals.get("n"),
                               subset=method if part == "all" else f"{method} | {part}")


def _forecast_readout(row: dict) -> str:
    """The model's rows are read through a small decoder; the window mean and the Fourier fits are not."""
    return "decoder" if "latent" in row["subset"] else "none"


def parse_test_card(d, runs, ctx):
    """experiments.eval.test_card: the class, period, phase and forecast cards of one run."""
    run = d.get("run") or run_of_ckpt(d.get("ckpt"))
    notes = []
    base = base_row(runs, run, notes)
    info = runs.get(run)
    _steps_from_file(base, notes, d.get("step"))
    if not info and isinstance(d.get("args"), dict):
        a = d["args"]
        base.update(seed=a.get("seed"), train_surveys=surveys_of(a.get("data")), recipe=Path(str(a.get("recipe") or "")).name)
        info = dict(window=a.get("window"))
    window = info.get("latents_window") or info.get("window")
    data_other = d.get("data")
    data_probe = info.get("latents_data") or data_other
    if not info.get("latents_data"):
        notes.append("survey of the class and period read-outs taken from the card's data, not from the latents file")
    shared = dict(base, window_days=window, card="test_card", commit=d.get("commit"), stars="all",
                  smoke=1 if (d.get("args") or {}).get("max_rows") else 0)
    cards = d.get("cards") or {}
    probe = dict(shared, survey=surveys_of(data_probe), fit_surveys=surveys_of(data_probe), fit_kind="own", readout="mlp",
                 split_version=split_version(data_probe))
    other = dict(shared, survey=surveys_of(data_other), split_version=split_version(data_other))
    cls = cards.get("class") or {}
    for key, block in cls.items():
        if key.startswith("class/") and isinstance(block, dict):
            for metric, value, std, reps in mean_std_rows(block):
                yield dict(probe, task="class", metric=metric, value=value, std=std, n_repeat=reps, pool=key.split("/", 1)[1],
                           split=cls.get("split"), note="; ".join(notes))
    per = cards.get("period") or {}
    logp = per.get("logp") or {}
    for key, block in logp.items():
        if key.startswith("logp/") and isinstance(block, dict):
            for metric, value, std, reps in mean_std_rows(block):
                yield dict(probe, task="period", metric=metric, value=value, std=std, n_repeat=reps, pool=key.split("/", 1)[1],
                           split=logp.get("split"), note="; ".join(notes))
    peak = per.get("peak") or {}
    for kind in ("strict", "alias"):
        for t, v in zip(peak.get("tolerances") or [], peak.get(kind) or []):
            yield dict(other, task="period", metric=f"peak_{t * 100:g}_{kind}", value=v, readout="peak", split=peak.get("split"),
                       n=peak.get("n"), note="; ".join(notes))
    phase = cards.get("phase") or {}
    for key, v in phase.items():
        if isinstance(v, list) and len(v) == 2 and num(v[0]) is not None:
            yield dict(other, task="phase", metric="cos_r2", value=v[0], subset=key, split=phase.get("split"), n=phase.get("n_stars"), note="; ".join(notes))
            yield dict(other, task="phase", metric="sin_r2", value=v[1], subset=key, split=phase.get("split"), n=phase.get("n_stars"), note="; ".join(notes))
    for task_name, blk in (cards.get("forecast") or {}).items():
        if not isinstance(blk, dict):
            continue
        split = (blk.get("protocol") or {}).get("split")
        for r in _forecast_rows(task_name, blk):
            yield dict(other, readout=_forecast_readout(r), split=split, note="; ".join(notes + [f"unit: {blk.get('unit')}"]), **r)


def parse_few_label(d, runs, ctx):
    """experiments.eval.few_label: class F1 from a few labelled stars per class."""
    lat = Path(str(d.get("latents") or ""))
    run = lat.parent.name
    notes = ["survey and window from the name of the latents file"]
    base = base_row(runs, run, notes)
    stem = re.sub(r"^latents(_v\d+)?_?", "", lat.stem)
    survey = re.sub(r"_(rows\d+|w\d+|test)$", "", re.sub(r"_(rows\d+|w\d+|test)$", "", stem)) or runs.get(run).get("train_surveys", "")
    m = re.search(r"_w(\d+)", lat.stem)
    window = float(m.group(1)) if m else runs.get(run).get("window")
    shared = dict(base, survey=survey, split="test" if d.get("test_latents") else "validation", window_days=window, fit_surveys=survey,
                  fit_kind="own", stars="all", card="few_label", task="class", split_version="unknown",
                  smoke=1 if "rows" in str(lat) else 0, commit=d.get("commit"))
    for pool, methods in (d.get("results") or {}).items():
        for method, per_n in (methods or {}).items():
            for n_lab, r in (per_n or {}).items():
                if not isinstance(r, dict):
                    continue
                sub = "all labels" if str(n_lab) == "0" else f"{n_lab} labels per class"
                for metric, mk, sk in (("macro_f1", "f1_mean", "f1_std"), ("acc", "accuracy_mean", None)):
                    if num(r.get(mk)) is not None:
                        yield dict(shared, metric=metric, value=r[mk], std=r.get(sk) if sk else None, n_repeat=r.get("draws"), readout=method,
                                   pool=pool, subset=sub, n=r.get("n_labels"), note="; ".join(notes + ["n is the number of labelled stars"]))


def parse_forecast(d, runs, ctx):
    """experiments.eval.card_forecast written alone: one key per task, the labels are in the key."""
    for name, blk in d.items():
        m = re.match(r"(.+?)_hide-", name)
        run = m.group(1) if m else ""
        task_name = name[len(run) + 1:] if run else name
        notes = ["run, survey and task from the name of the entry"]
        base = base_row(runs, run, notes)
        sm = re.search(r"_hide-[^_]+_([A-Za-z]+)", name)
        split = (blk.get("protocol") or {}).get("split")
        for r in _forecast_rows(task_name, blk):
            yield dict(base, survey=sm.group(1) if sm else "", split=split, window_days=runs.get(run).get("window"),
                       readout=_forecast_readout(r), stars="all", card="forecast", split_version="unknown", smoke=1 if "rows" in ctx["file"] else 0,
                       note="; ".join(notes + [f"unit: {blk.get('unit')}"]), **r)


def _share(x) -> str:
    return f"{float(x) * 100:g} % of the labels"


def parse_frozen_share(d, runs, ctx):
    """The few-label probe table: the class read-out fitted on a share of the training labels, on a frozen encoder.
    Files written since 2027-01-02 say which encoder, which stars and which surveys; older ones do not, and get a note."""
    run = Path(str(d.get("run") or "")).name
    told = "split" in d and "surveys" in d
    notes = ["seed is the seed of the draw of the labelled stars"]
    if not told:
        notes.insert(0, "the split and the survey are not in the file")
    if d.get("encoder"):
        enc = f"encoder: {d['encoder']}"
        if d.get("encoder_init_from"):
            enc += f", started from {d['encoder_init_from']}"
        if d.get("encoder_label_share") is not None:
            enc += f", trained with {_share(d['encoder_label_share'])}"
        notes.append(enc)
    # which epoch of the probe is scored: files from before 2027-01-02 picked it on the whole validation split
    notes.append(f"probe epoch: {d.get('select') or 'best epoch on validation'}")
    base = base_row(runs, run, notes)
    info = runs.get(run)
    surveys = "+".join(d["surveys"]) if told else info.get("train_surveys", "")
    for share, blk in (d.get("shares") or {}).items():
        for key, block in blk.items():
            if not (key.startswith("class/") and isinstance(block, dict)):
                continue
            for metric, value, std, reps in mean_std_rows(block):
                split = (d.get("select_split") if metric == "val_best" else d.get("split")) if told else ""
                yield dict(base, card="frozen_share", task="class", metric=metric, value=value, std=std, n_repeat=reps, readout="mlp",
                           pool=key.split("/", 1)[1], subset=_share(share) + f", draw {d.get('seed')}", n=blk.get("n_fitted"), split=split or "",
                           window_days=d.get("window_days", info.get("window")), stars="all", split_version=split_version(info.get("data")),
                           survey=surveys, fit_surveys=surveys, fit_kind="own", note="; ".join(notes))


def parse_head_score(d, runs, ctx):
    """The class head a run was trained with (supervised or fine-tuned), scored as it is."""
    run = run_of_ckpt(d.get("ckpt"))
    notes = ["survey is the run's training data"]
    base = base_row(runs, run, notes)
    _steps_from_file(base, notes, d.get("step"))
    info = runs.get(run)
    subset = _share(d["label_share"]) if d.get("label_share") is not None else ""
    for split in ("validation", "test"):
        blk = d.get(split) or {}
        for how, scores in blk.items():
            if not isinstance(scores, dict):
                continue
            for metric, value in scores.items():
                if num(value) is not None:
                    yield dict(base, card="head_score", task="class", metric=metric, value=value, readout="own head", pool=how, split=split,
                               subset=subset, n=blk.get("n_stars"), window_days=info.get("window"), stars="all", commit=d.get("commit"),
                               split_version=split_version(info.get("data")), survey=info.get("train_surveys", ""),
                               fit_surveys=info.get("train_surveys", ""), fit_kind="own", note="; ".join(notes))


def parse_target_fold(d, runs, ctx):
    """experiments.eval.target_fold: the share of points whose learned target decodes to the wrong brightness."""
    for run, blk in d.items():
        notes = []
        base = base_row(runs, run, notes)
        for key, vals in blk.items():
            if key.startswith("noise ") and isinstance(vals, dict):
                for metric, value in vals.items():
                    if num(value) is not None:
                        yield dict(base, card="target_fold", task="fold", metric=metric, value=value, readout="none", subset=f"{key} {blk.get('unit') or ''}".strip(),
                                   n=blk.get("n_points"), stars="all", split_version=split_version(runs.get(run).get("data")), note="; ".join(notes))
        for i, turns in enumerate(blk.get("turns") or []):
            yield dict(base, card="target_fold", task="fold", metric="turns", value=len(turns), readout="none", subset=f"target number {i}",
                       n=blk.get("n_points"), stars="all", split_version=split_version(runs.get(run).get("data")), note="; ".join(notes))


def _is_forecast_block(v) -> bool:
    return isinstance(v, dict) and any(isinstance(m, dict) and isinstance(m.get("all"), dict) for m in v.values())


def kind_of(d) -> str | None:
    if not isinstance(d, dict) or not d:
        return None
    k = set(d)
    if {"fit", "score", "score_split"} <= k:
        return "readout"
    if {"a", "b", "what"} <= k and ("class" in k or "period" in k):
        return "pair_errors"
    if {"a", "b", "all"} <= k:
        return "pair_period"
    if "cards" in k and ("run" in k or "ckpt" in k):
        return "test_card"
    if {"results", "draws", "methods"} <= k:
        return "few_label"
    if {"run", "shares"} <= k:
        return "frozen_share"
    if "ckpt" in k and ("validation" in k or "test" in k) and any(isinstance((d.get(s) or {}).get("logits"), dict) for s in ("validation", "test")):
        return "head_score"
    if all(isinstance(v, dict) and "turns" in v for v in d.values()):
        return "target_fold"
    if all(_is_forecast_block(v) for v in d.values()):
        return "forecast"
    return None


PARSERS = dict(readout=parse_readout, pair_errors=parse_pair_errors, pair_period=parse_pair_period, test_card=parse_test_card,
               few_label=parse_few_label, forecast=parse_forecast, frozen_share=parse_frozen_share, head_score=parse_head_score,
               target_fold=parse_target_fold)


# ---------------------------------------------------------------- collect, write, merge
def collect(results: list[Path], run_roots: list[Path], machine: str):
    runs = Runs(run_roots)
    rows, skipped = [], []
    files = []
    for root in results:
        files += [(root, p) for p in sorted(root.rglob("*.json"))]
    for root in run_roots:
        files += [(root, p) for p in sorted(root.glob("*/test_card.json"))]
    for root, path in files:
        rel = str(path.relative_to(root))
        d = load(path)
        kind = kind_of(d)
        if kind is None:
            skipped.append(f"{root}/{rel}: " + ("not readable as JSON" if d is None else "shape not known"))
            continue
        group = "test_card" if kind == "test_card" else (Path(rel).parts[0] if len(Path(rel).parts) > 1 else "")
        stamp = time.strftime("%Y-%m-%d %H:%M", time.gmtime(path.stat().st_mtime))
        ctx = dict(file=rel)
        try:
            got = [dict(r, group=group, machine=machine, file=rel, mtime=stamp, card=r.get("card") or kind) for r in PARSERS[kind](d, runs, ctx)]
        except Exception as e:  # one odd file must not stop the table; it is listed
            skipped.append(f"{root}/{rel}: {kind}, failed with {type(e).__name__}: {e}")
            continue
        if not got:
            skipped.append(f"{root}/{rel}: {kind}, no numbers found")
        rows += got
    return rows, skipped


def clean(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(round(v, 6)) if v == v else ""
    return v


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=NAMES, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: clean(r.get(c)) for c in NAMES})


def paper_group(row, rules) -> str:
    """The group of a row under the rules of paper_runs.json: the first pattern that matches the run name (or, for a
    row without a run, the path of its file) wins; nothing matches -> history."""
    name = row.get("run") or row.get("file") or ""
    for pattern, group in rules:
        if fnmatch.fnmatchcase(name, pattern):
            return group
    return "history"


def merge(folder: Path):
    rules_file = folder / "paper_runs.json"
    rules = json.loads(rules_file.read_text())["rules"] if rules_file.exists() else []
    seen, rows = {}, []
    for p in sorted(folder.glob("*.csv")):
        if p.name == "all.csv":
            continue
        with p.open() as f:
            for r in csv.DictReader(f):
                k = tuple(r.get(c, "") for c in KEY)
                if k in seen and seen[k].get("mtime", "") >= r.get("mtime", ""):
                    continue  # the same number from the same file on two machines: keep the newer one
                seen[k] = r
    rows = list(seen.values())
    for r in rows:
        r["paper"] = paper_group(r, rules)
    write_csv(rows, folder / "all.csv")
    payload = dict(columns=[dict(name=c, about=a) for c, a in COLUMNS], rows=rows)
    (folder / "all.js").write_text("window.RESULTS = " + json.dumps(payload) + ";\n")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", nargs="*", default=["experiments/results"], help="folders with result files (searched in depth)")
    ap.add_argument("--runs", nargs="*", default=["experiments/runs"], help="folders that hold one folder per trained model")
    ap.add_argument("--machine", default=None, help="name of this machine; the table is written to <out>/<machine>.csv")
    ap.add_argument("--out", default="experiments/tables")
    ap.add_argument("--merge", action="store_true", help="only join the tables in --out into all.csv and all.js")
    args = ap.parse_args()
    out = Path(args.out)
    if not args.merge:
        if not args.machine:
            raise SystemExit("give --machine (for example delta or quest), or --merge")
        rows, skipped = collect([Path(p) for p in args.results if Path(p).is_dir()], [Path(p) for p in args.runs if Path(p).is_dir()], args.machine)
        write_csv(rows, out / f"{args.machine}.csv")
        (out / f"{args.machine}.skipped.txt").write_text("\n".join(skipped) + ("\n" if skipped else ""))
        print(f"{len(rows)} numbers from {len({r['file'] for r in rows})} files -> {out / (args.machine + '.csv')}")
        print(f"{len(skipped)} files not used (listed in {out / (args.machine + '.skipped.txt')})")
        for s in skipped[:20]:
            print("  ", s)
    rows = merge(out)
    print(f"merged: {len(rows)} numbers -> {out / 'all.csv'} and {out / 'all.js'}")


if __name__ == "__main__":
    main()
