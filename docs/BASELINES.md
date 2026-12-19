# Baselines: where to start

For whoever runs the baselines of the ICML paper. The plan behind this page is in `docs/PLAN.md`
("The ICML paper: how to write it"). `docs/CODE-MAP.md` lists every file and its main names.

## The main recipe of the paper

`experiments/recipes/enc_ln4pat.toml`. A recipe file holds only what it changes and names its parent with
`extends`; the chain is `base` -> ... -> `enc_ln4` -> `enc_ln4kpa` -> `enc_ln4pa` -> `enc_ln4pat`. What it
comes to (everything that differs from the defaults of `experiments/train.py`):

| Part | Setting |
|---|---|
| Encoder | `size = "wide"`: width 384, 6 layers, 6 heads; the period layer on (`spectral`), its loss against the catalogue period at weight 0.5 (`spectral_aux`, training only) |
| Input | one token per observation; windows of 250 days, 16 to 256 points; scaling `norm = "asinh"` |
| Method | JEPA with no EMA (`jepa`, `jepa_no_ema`), SIGReg on the targets |
| Views | 2 global and 2 local (`views = [2, 2]`); a global view keeps 0.8 of the window's points; a local view is a stretch of 60 to 200 days (`local_span`) with about 0.5 of the window's points (`view_keep`); one band is dropped in 1 view of 5; only the local views predict |
| Predictor | width 192, 2 layers; it is told the time and band of each hidden point, and the phase from the encoder's own period (`phase_rope = 4`, `phase_freq = "local"`) |
| Target | a small network on the point's own brightness, 1 number wide (`target_tied`, `target_input = "embed"`, `jepa_proj = 1`), standardised over the batch exactly (`target_norm`, `target_eps = 1e-30`) |
| Training | 53,600 steps on one survey (76,000 on three), batch 160, no class balance |

`enc_ln4pact` is the same with training windows of 100, 250, 500 and 1,000 days. It is a candidate, not yet
the main recipe.

Do not use `enc_ln4pa` or `enc_ln4pac`: they lack `target_eps` and one long run of `enc_ln4pa` collapsed.

Train and score one run (from the repo root; the job files are written for Delta AI and Slurm):

```
sbatch --job-name=NAME --export=ALL,OUT=experiments/runs/NAME experiments/jobs/train.sh enc_ln4pat --data DATA_FOLDER
sbatch experiments/jobs/test_card.sh NAME
```

Before a long run: `sbatch experiments/jobs/smoke.sh "enc_ln4pat --data DATA_FOLDER"` (60 steps). A healthy
run prints `target std 1.000` in every line and a `pred r2` that rises above 0 within 3,000 steps.

## The rule for a baseline

Same encoder size, same data, same input, same number of steps, same evaluation. Only the training loss changes.

The period layer stays in every baseline: it is part of the architecture. Its loss against the catalogue
period is ours, so a baseline does not get it (decided 2026-12-16): `spectral_aux = 0.0`. One baseline, the
masked autoencoder, is also run with that loss (`bl_mae`), to show what it adds to period regression on a
method that is not ours.

- The encoder and the tokens: `experiments/backbone.py`, `experiments/windows.py`, built in
  `experiments/train.py`. Keep `size`, the period layer, the window and the scaling as in the table.
- The views: `experiments/views.py`, `make_views`. Use it as it is for the pairs of a contrastive loss and
  for the crops of DINOv2 (global views = global crops, local views = local crops).
- Our loss, for reference: `experiments/jepa.py`, `TokenJEPA` and `forward_views`. A new loss goes in as a
  new option; an old recipe must give the same numbers as before.
- One setting may be tuned per baseline: three values, chosen on validation stars. Test stars are scored
  once, at the end.

The baselines (decided 2026-12-15):

| Baseline | Notes |
|---|---|
| Masked autoencoder (the original RoMAE) | Ready: recipe `bl_romae` (period layer on, no period loss). Recipe `bl_mae` is the same with the period loss. Check with the 60-step job before a long run |
| Contrastive (InfoNCE) | To build |
| DINOv2 style | To build. Teacher and student as its authors built it (the EMA is part of that method) |
| Supervised: the same encoder trained with the class labels | Ready: recipe `bl_sup` (`--supervised`: a linear head on the window's state, cross-entropy loss, nothing hidden; the head is saved as `cls_head`). A reference row for classification only |
| Hand-made features, random weights | Reference rows |

The matched recipes (2026-12-18): `bl_mae2`, `bl_romae2`, `bl_sup2`. The candidate final recipe of our model
(`enc_ln4pact_s02_p2`) differs from the older main recipe in four settings of the data and the encoder, none
of them about JEPA: the asinh turning point (0.2 mag), training windows of mixed length (100, 250, 500 and
1,000 days), the period layer's frequency grid (twice as fine) and twice the steps. The `...2` recipes are
the old baseline recipes with these four settings, so only the training loss differs from ours again. The
paper's baseline rows come from them, not from `bl_mae`, `bl_romae`, `bl_sup` (those match `enc_ln4pat`).

- Steps: the same as our run on the same data. 107,200 on ZTF (in the recipe); `--steps 165000` on run D
  (ZTF + ASAS-SN + CSS, 65,942 training stars).
- Run the 60-step check first (`experiments/jobs/smoke.sh`): mixed windows were never run on a GPU with
  these losses. Four steps on simulated data on a CPU pass (2026-12-18).
- If the tuning changes the steps of our model, the baselines are run again at the new length.

Three kinds of pairs for the contrastive loss and DINOv2; the kind is the one setting to tune:

1. two views of one window (what our model uses);
2. two windows of the same star at different times;
3. the same star seen by two surveys. Given to the baselines only; our model does not get it.

A caution for pair 1: two views of one window share the observing nights, so a model can match them by
the pattern of times alone.

These baselines have no predictor, so they have no row in the forecasting tables.

## Data

On Delta AI, new split: `/projects/bfrf/data/PC_matches_v2/` (`ZTFxPC`, `ASASSNxPC`, `ATLASxPC` and the
three-survey sets). Old-split numbers (`/projects/bfrf/data/PC_matches`) are never mixed with new ones.

The surveys of the paper (decided 2026-12-15): train on ZTF, ASAS-SN and CSS; test on ATLAS and LINEAR, never
seen in training. All five on the new split (checked 2026-12-16: one split per star, the same split as our
new-split ZTF set): `/work/hdd/bfrf/StarEmbed-shared/data/PC_matches/` on Delta AI, and on Quest.

There is no merged set of the three training surveys. The loader joins them: give `--data` the folders
joined with `+`, and every star becomes one record with the points of every set (checked against
`ZTF-ATLAS-ASASSN-union`: the same records). With `R` the folder above:

| Run | `--data` |
|---|---|
| A: ZTF | `R/ZTFxPC` |
| B: ZTF + ASAS-SN | `R/ZTFxPC+R/ASASSNxPC` |
| C: ZTF + CSS | `R/ZTFxPC+R/CSSxPC` |
| D: all three (the main model, and the data of every baseline) | `R/ZTFxPC+R/ASASSNxPC+R/CSSxPC` |

Do not train on a set with ATLAS inside (`ZTF-ATLAS-ASASSN-union`, `-min2`, `-isect`): ATLAS is a test survey.

StarEmbed (the public benchmark, 7 classes): `python -m experiments.make_starembed` writes it in our layout.
A model scored on it must be trained on its own training split: 79 % of its test stars are in our ZTF
training split.

## Evaluation

`experiments/jobs/test_card.sh` runs the class, period, phase and forecast cards of a run
(`experiments/eval/`). A baseline is read through the same cards; a card that needs a predictor is skipped
for it. Final tables are given at three window lengths (100, 250 and 1,000 days): `docs/PLAN.md`,
"The evaluation rule".
