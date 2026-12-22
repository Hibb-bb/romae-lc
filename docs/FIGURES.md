# Qualitative figures: to-do

Pictures for the main paper or the appendix. All on VALIDATION stars. Examples are picked by a fixed rule
(for example the star at the median distance from its class centre), not by eye. Every picture is backed by
a number computed in the full latent space, because a 2-D map can show structure that is not there.

Script: `experiments/eval/fig_embed.py`; job: `experiments/jobs/fig_embed.sh RUN [RUN ...]`. It reads the
latent caches that `xsurvey_unseen.sh` made (`latents_v2_SURVEY.pt` next to the checkpoint). Output:
`experiments/results/figures/embed/`. UMAP needs the package `umap-learn`; without it the maps are t-SNE and
the figure says so.

## What the script makes today

| Figure | File | The question |
|---|---|---|
| Period gradient as surveys are added | `RUN_gradient_CLASS.png`, numbers in `RUN_gradient.json` | Inside one class, is there a period gradient in the map? Is it still ONE gradient when a second and a third survey are added, or one island per survey? |
| Class panels | `RUN_class.png` | Where does each class sit in the map of all stars and surveys? |
| Survey map with same-star lines | `RUN_survey.png` | Do the surveys overlap? Does the same star land in the same place in two surveys? |
| Nuisance | `RUN_nuisance.png` | Does the layout follow the number of points (data quality) or the star? |
| Nearest stars | `RUN_neighbours_CLASS.png` | Do the nearest stars in the embedding have the same light-curve shape, in the same survey and in another one? |

Every figure also comes with each survey's own mean taken off first (`--centre`, files `..._centred`).

The numbers of the gradient figure, per class and per set of surveys:

- `r2_all`: R2 of log period predicted from the 10 nearest stars (the same star is never its own neighbour).
- `r2_across`: the same with neighbours from the OTHER surveys only. Close to `r2_all`: the surveys share the
  layout. Far below: each survey has its own layout.

## To do

Runs: the main model and, for at least one figure, a baseline with the same settings (`bl_mae2_zac`), so the
figure makes a point for us and not for encoders in general.

- [ ] Gradient figures on ZTF + ASAS-SN + CSS for the main model, every class with 200 stars or more.
      First look: EW/EB, EA, RRAB, RRC, DSCT. The numbers `r2_all` and `r2_across` in one table.
- [ ] The same for `bl_mae2_zac` and `bl_sup2_zac`. Is the gradient ours, or does every encoder have it?
- [ ] The gradient with the unseen surveys added: ZTF, then + ATLAS, then + LINEAR
      (`SURVEYS="ZTF ATLAS LINEAR"`). A gradient that holds on a survey the encoder never saw is the stronger
      picture.
- [ ] Eclipsing binaries as one family: EA, EW/EB together in one map, coloured by period and by class.
      Do they form one band from detached to contact? (Needs `--classes` to take a group of classes: small
      change.)
- [ ] RR Lyrae coloured by amplitude as well as period (the period-amplitude relation). Needs the amplitude
      in the cache or from the light curves: small change.
- [ ] Nearest-star figures for 4 to 6 classes, one failure case kept.
- [ ] Survey map: report the median distance between the same star in two surveys against a random star,
      without and with `--centre`.
- [ ] Nuisance: add the noise level and the mean brightness (they are not in the cache today).
- [ ] Install `umap-learn` on Quest (or keep t-SNE and say so in the caption). Check that the picture does
      not depend on the seed: two seeds side by side for one class.

Needs a checkpoint (not only the caches), so it runs on Quest or after the checkpoints are copied:

- [ ] Prediction pictures: one star per class, the points the model saw, and the hidden points predicted and
      read back as brightness, folded on the period. A second version predicts another band or survey.
- [ ] One star's points traced by phase: the per-point outputs of the encoder, coloured by phase. A periodic
      star should give a closed loop.
- [ ] The period layer's own spectrum next to a standard periodogram, the true period marked.
- [ ] The learned target: the two target numbers against brightness.

## How to read the trial

The trial on 150 stars per survey (an older ZTF-only checkpoint) showed one island per survey and
`r2_across` below `r2_all`. It is a check that the script runs, not a result.
