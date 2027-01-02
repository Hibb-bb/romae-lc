# Plan and to-do list

**Two submissions (decided 2026-11-24).**

1. **ICML: a cross-survey world model trained with JEPA.** This file. The plan of 2026-11-03 below still
   holds, with the changes in "Cross-survey JEPA: where the ICML plan stands (11-24)" further down.
2. **An astronomy journal: period finding with the spectral layer.** `docs/PLAN-PERIOD.md`.

Both share the encoder and the spectral layer. A run that helps one paper is reported in that paper's file.

**The ICML plan below was agreed 2026-11-03.** The sections after it are the
older period / phase plan, kept as history. Every item carries a status: **done**, **alive**
(still the plan), **parked** (not wrong, not now), **dropped** (with the reason). Dates are absolute.

## Status and to-do list (2027-01-02)

This section is the current state. It matches the "Status and to-do list" of the Google doc "Publication
Plan" (revised 2027-01-01). Where an older section below says something else, this section holds.

**The recipe is fixed: `enc_ln4pact_s02_p2`**, without the cut gradient. Encoder width 384, 6 blocks;
predictor width 192, 2 layers; the period layer after block 2; the phase as a position of the predictor
(J = 4); asinh scaling with the turning point at 0.2 mag; training windows of 100, 250, 500 and 1,000 days;
a target two numbers wide; 165,000 steps on ZTF + ASAS-SN + CSS (107,200 on ZTF alone). ATLAS and LINEAR are
never trained on. Only a fatal fault reopens the recipe.

**Baselines, same encoder, data and steps:** RoMAE (`bl_romae2`), RoMAE + Period Loss (`bl_mae2`), and the
supervised model (`bl_sup2`) as a reference that uses class labels. Hand-made features with a random forest
as a second reference. InfoNCE and DINOv2 rows come from Hong-Yu. Fine-tuned rows are `ft_*`.

**Read-outs:** the MLP probe is the main read-out; a linear column is added. The period from the peak of the
period layer, with nothing fitted, is a paper number.

**Paper:** 8 pages, two columns. Abstract 2027-01-14, full paper 2027-01-22. One main table, one wide figure
with several panels (few labels, StarEmbed, physical values, period, forecast), one small table of design
choices. Terms: view, context, query, outcome. The setup is part of the method section (4.1). Drafts exist
for the method, the experiments (in part), the related work and two appendices; none is compiled yet.

### Results with the fixed recipe (all preliminary)

One pretraining seed, 165,000 steps, new split, test stars unless said otherwise. Class F1 / period within
10 %, the read-out fitted on each survey:

| Model | ZTF | ASAS-SN | CSS | ATLAS (unseen) | LINEAR (unseen) |
|---|---|---|---|---|---|
| Ours | .689 / .750 | .667 / .689 | .567 / .582 | .585 / .614 | .556 / .553 |
| RoMAE | .680 / .638 | .621 / .584 | .514 / .451 | .557 / .528 | .511 / .496 |
| RoMAE + Period Loss | .670 / .709 | .641 / .652 | .524 / .465 | .561 / .535 | .509 / .475 |
| Supervised (uses labels) | .715 / .772 | .670 / .714 | .590 / .583 | .615 / .648 | .562 / .566 |
| Hand-made features (class F1 only) | .613 | .531 | .542 | .522 | .429 |

- Among the models trained without class labels, ours is the best in every cell.
- Few labels, 1 % of the training labels (659 stars), class F1, frozen / fine-tuned, three draws: ours
  .522 / .517; RoMAE .469 / .493; RoMAE + Period Loss .442 / .486; supervised from nothing .453.
- Strict test (one read-out fitted on the three seen surveys, used unchanged): every model loses much on the
  unseen surveys. Class F1 on ATLAS: ours .480, RoMAE .441, RoMAE + Period Loss .468, supervised .541. Our
  period score on ATLAS falls from .614 to .389. LINEAR, class F1 / period: ours .444 / .472, RoMAE
  .345 / .245, RoMAE + Period Loss .391 / .346, supervised .415 / .396 (from the other machine, 2027-01-02).
- Period from the peak of the period layer, nothing fitted (validation stars, the 152,000-step model, 3,893
  stars common to the surveys): ZTF .813, ASAS-SN .721, CSS .570, ATLAS .676, LINEAR .450. The MLP read-out
  on the same stars: .748, .674, .600, .637, .566.

### How results are kept (2027-01-02)

Every result file is read into one flat table, one row per number: `experiments/eval/collect.py`, one CSV per
machine in `experiments/tables/`, explained in `docs/RESULTS-TABLE.md`. Paper tables are to be made from it.
A results page that runs on a laptop is built from the same table.

### To do, by priority

Tier 1: needed for the claims of the paper.

- Three pretraining seeds for the main table, ours and the baselines.
- The InfoNCE and DINOv2 rows (Hong-Yu).
- The linear read-out column for all models.
- The StarEmbed protocol: our number next to hand-made features with a random forest (0.804).
- Forecast: score the baselines, with both metrics.
- The same-star analysis for the baselines (queued on Delta).
- The read-outs at 100 and 1,000 days (queued on Delta, validation stars first).

Tier 2: makes the paper complete.

- Few labels at 10 %, and on the unseen surveys.
- Physical values from Gaia on the final model.
- The table of design choices: the summary loss on the CLS output (job 3899559), the predictor without the
  phase, the cut gradient, the period layer on and off.
- The period from the peak on test stars, per survey, also for RoMAE + Period Loss.
- The pretraining-survey runs B and C.
- Figures: the overview of the model, and the wide results figure.

Tier 3: only if time allows.

- Cross-survey prediction on six pairs of surveys; classifying a light curve after it is translated to a
  seen survey.
- ELAsTiCC. Model size. A Gaussian process as a forecast baseline.

### Open decisions

- How far the paper uses the words "world model".
- Whether the rule on what the target may contain is a section of its own.
- Which panels go in the wide figure. This decides which baseline runs are needed.
- Whether ELAsTiCC and cross-survey prediction stay in the paper.
- The length of the method section.


## The ICML paper: how to write it (planned 2026-12-14)

### The recipe is frozen after one last round

Hard stop set by the user on 2026-12-14. The last round, on the other machine with the new split:
`enc_ln4kp` (SIGReg over the batch), `enc_ln4kpa` (+ asinh), `enc_ln4kpaw` (+ `--pred-norm window`), read
against `enc_ln4k` and `enc_ln4ka`. Then the recipe is picked from these and fixed, unless something fatal
shows (collapse, NaN, a shortcut, a clear loss on a headline number beyond seed noise: about 0.05 on the
forecast, about 0.015 on class F1). How the pick is made:

1. SIGReg over the batch, unless `enc_ln4kp` is clearly worse than `enc_ln4k`.
2. asinh is the default scaling (decided by the user on 2026-12-14; this replaces "asinh if its forecast is
   within 0.05 of the standard scaling"). The reason is the design, not a score: the standard scaling divides
   every star by its own scatter, so it removes the amplitude, and the model gets it back through the error
   input (Gaia readout of `enc_ln2`, with / without the error input: RR Lyrae amplitude 0.85 / 0.73, mean
   brightness 0.82 / 0.40). And "what did the other survey measure" only has a physical unit, magnitudes,
   with asinh; with the standard scaling the target is in units of the other survey's own scatter. The
   numbers agree: `enc_ln4ka` is ahead of `enc_ln4k` on the period from few points in every cell, most on
   ASAS-SN and CSS (about +0.06; one seed, preliminary).
   Only a fatal fault brings the standard scaling back: training fails or collapses; or class F1 drops by
   more than 0.03 (two times the seed noise); or the period score falls below the standard scaling. A lower
   forecast score alone does not count: with asinh the model must predict the real amplitude.
   Still open inside asinh: the loss per window (`enc_ln4kpaw` against `enc_ln4kpa`).
   The turning point of asinh is 0.2 mag (`norm_soft = 0.2`, recipe `enc_ln4pat_s02`; fixed by the user on
   2026-12-18; the user had reopened this one setting on 2026-12-16). Why not 0.05: class F1 on ZTF is about
   .03 lower (validation .602 against .618 / .607; test .599 against .632 / .632; one seed of 0.05, seed noise
   about .012). Why not the median only: the readouts cannot tell it from 0.2 (validation, two seeds each:
   class F1 .612 / .613, log-period R2 .845 / .841), so the tie-break is the balance inside a batch
   (long-period variables carry 27 % of the batch signal with the median only, 8 % with 0.2) and a limit on
   outliers. Seed noise measured here, to judge later runs: about .012 on class F1, .03 to .07 on the
   forecast cards.
   The scaling does NOT decide the fold of the learned target (share of points decoded to the wrong
   brightness, full runs, experiments.eval.target_fold): `enc_ln4pat` with 0.05 has 0.1 % on ZTF and 33 % on
   three surveys; 0.2 has 5 % on ZTF (two seeds, wiggles in the far tails), 2.8 % with mixed windows on ZTF
   and 8.4 % on ATLAS (two turns at +0.18 and +0.31 mag); the median only 8 %. So the fold depends on the data
   or the run, and a one-number target can fold with any scaling. (An earlier note here gave 17.5 % for 0.05
   on ZTF: that was `enc_ln4ka`, another recipe.) A 3,500-step run cannot show a fold; it grows late.
   The target is two numbers wide (`jepa_proj = 2`; decided by the user on 2026-12-18; recipes
   `enc_ln4pat_s02_p2` and `enc_ln4pact_s02_p2`): a bend in one number loses nothing while the other differs
   there. Not yet shown by a full run. The fold share is logged at every validation step (`fold_wrong`).
   The control is the one-number three-survey run with 0.2 (`enc_ln4pat_s02_union`).
   Mixed windows are in (training windows of 100, 250, 500 and 1,000 days; decided by the user on 2026-12-18).
   Evidence: three surveys, 0.05, test: class F1 .719 against .698, period within 10 % .773 against .751,
   forecast .02 to .05 lower; ZTF, 0.2, test: class .639 against .632 / .632, period within 10 % .760 against
   .700 / .704, forecast level (the mixed run has 7 % fewer stars and twice the steps).
   So the candidate for the final recipe is `enc_ln4pact_s02_p2` (mixed windows, 0.2, target two wide). It
   needs one full run before the tuning starts.
3. Class balance and long windows: a soft no. Off in the base recipe; simple switches to try again with a
   larger pretraining set.
4. Synthetic stars: off. They belong to the period paper.

Ideas that wait for later: see the parking list below.

### Framing

A world model of variable stars, with one general method lesson inside it. Not a pure method paper (one
domain; the method parts are small one by one).

- The star is the world. The surveys are sensors. The model holds a state from a few noisy points and
  answers: what would this star look like at time t, in band b, seen by survey s?
- The method lesson: when the predictor is told where to look (time, band), the target must not contain
  what the predictor was told. Evidence: the failed `le` family and its diagnostics.
- "World model" is defined by what the model does, each part with a test: (1) it builds a state from partial
  observations; (2) it answers queries about times and bands it did not see, at any distance; (3) the state
  is about the star, not the survey.
- Say it before a reviewer does: nothing we do changes the star. The only action is the choice of the
  observation (when, which band, which survey). It changes what is seen, not the world.

The formal picture (a partly observed process whose actions only choose the observation):

| Part | Usual world model | Ours |
|---|---|---|
| State change | `p(s' | s, a)` | `p(s' | s)`: runs by itself; for a periodic star only the phase moves |
| Observation | `p(o | s)` | `p(o | s, a)` with a = (time, band, survey) |
| Updating the belief | Bayes filter | the same filter, simpler: the action is not in the state change |
| What an action is worth | reward from the changed world | information only: how much the next look narrows the belief |
| "What if" questions | need a changed world, never seen | the same world under another look: other surveys did see it, so it can be checked |

Two consequences for the writing. (a) Cross-survey prediction is a tested "what if" on the sensor, the only
kind this field allows. (b) For a strictly periodic star the state is a fixed set of numbers and the model
is close to a neural process (context points in, a function of time and band out). Cite that work and say
what differs: prediction in latent space, a state that is reused for readouts, several surveys.

Title: keep "world model" out of the title unless the planning task below is in the paper.

### Wording and the setup section (agreed 2026-12-14)

- **Terms.** `o = (m, sigma)` is a **measurement**. `q = (t, b, v)` (time, band, survey) is the
  **measurement setting**. `p(o | s, q)` is the measurement model. Do not call `q` an action or a query.
  Say once that one observation of a survey gives one measurement.
- **A sentence to use in the paper:** "a world model where the action is a measurement".
- **The setup is short** (about half a page), with no definitions, theorems or proofs. This is a model
  paper: the math is just enough to carry the main concept, which is the contrast with control.
  1. A population of dynamical processes, one per star. A hidden state `s_t` that changes by a law of its
     own, `p(s' | s)`.
  2. A survey sees the star at scattered times. A measurement `o` under a setting `q`, from `p(o | s_t, q)`.
     A light curve is a set of pairs `(q_i, o_i)`.
  3. The contrast, as a small table: control has `p(s' | s, a)` and `p(o | s)`; ours has `p(s' | s)` and
     `p(o | s, q)`. In control the action changes the world. Here we only choose how to look.
  4. The model: an encoder builds `z` from part of the light curve; a predictor answers for any setting,
     `h(z, q)`, in latent space.
- The periodic case is not part of the setup (one sentence with the data). Uneven sampling is described
  with the data. The hidden Markov model is not named. Layer definitions go to the appendix.
- The target rule is a design principle in words, after the model section, with one figure or table row
  from the failed runs. No formal statement.

### Claims and tasks

| Claim | Task | Status |
|---|---|---|
| Answers queries | forecast the tail, fill a gap, fill a phase gap | have |
| | accuracy against how far ahead | partly (bins by distance) |
| | see one band, predict the other | to do, cheap |
| | see one survey, predict what another measured | to do FIRST after the freeze: it decides the framing |
| Holds a state | period (readout and peak), class with all and with few labels | have / partly |
| | physical values from Gaia (`gaia_probe`) | have |
| | find more like this one (nearest neighbours of the state; rare classes, flagged stars) | to do, cheap |
| State is about the star | same star across surveys, with ceiling, wavelength-only and survey-only rows | have (fair table) |
| | train on 1, 2, 3 surveys, test on an unseen one | to do |
| Surprise | prediction error as a score for odd stars (the 140 flagged stars of the new split) | to do, cheap |
| Stretch: planning | the model picks its next observation (the time where its two best periods disagree most) | only if time allows |

Baselines: window mean, Fourier fit, ceiling (have); a Gaussian process; hand-made features; earlier
light-curve models (Astromer, ROMAE): none of these earlier models runs here yet.

### What the model gives a reader (contributions or features in the writing)

Impact does not need a discovery. It needs a result checked against something the field already trusts, and
a product people can use. Four results to aim for, nearest first:

1. **It corrects a published catalogue.** Of 1,705 Cepheids the fine search disagrees with the catalogue
   period for 95 (24 double, 19 half, 3 triple, 49 other). To do: show which period is right (fold the light
   curves, check other surveys). A wrong Cepheid period is a wrong distance. No telescope time needed.
2. **It predicts what another telescope saw.** ZTF in, the ASAS-SN measurements of the same star out. The
   main surprise of the paper, and the same test as in the table above.
3. **It reads physics that normally needs more data.** For example the metal content of an RR Lyrae star
   from about 30 points, where the Fourier formula needs a few hundred. Checked against spectra and
   against the formula.
4. **It finds known rare objects again without being told**, and lists new ones of the same kind, checked
   against archives.

The product, released with the paper: the weights, and a catalogue with our period, class and state for
every ZTF variable (the Chen catalogue has about 780,000).

Science studies for later, not for this paper: a map from RR Lyrae metal content; eclipsing binary
parameters with a simulator and the frozen state as the summary; Cepheids and the shape of the disc (the
model does little of the work there).

### Gaps to close

1. "Label-free" is not fully true: the period layer is trained with the catalogue period. One run without
   that loss (an ablation, allowed after the freeze), or the wording "no class labels".
2. No single state vector: the tokens are averaged. State it; do not change the model.
3. All our stars are periodic. One small test on stars that are not, or limit the claim.
4. Seeds: three per table. Two seeds of `enc_ln4` differed by 0.05 on the forecast.
5. The main risk: the forecast is modest (0.64 against 0.59 for a Fourier fit, ceiling near 0.87). If
   cross-survey prediction is strong, the paper is a world model paper. If not, it leans on the state and
   the survey groups and reads as a representation paper.

### Outline (revised 2026-12-14 after a look at AION-1, the light-curve JEPA paper and StarEmbed)

1. Introduction: the science problem first, then the ML gap. Contributions.
   Confirmed by the user on 2026-12-15: an AI-for-science paper, astronomers review at ML conferences, and
   the astronomer co-authors write the parts that need their knowledge. Paragraph 1 does not say "each
   survey has its own models": the user's point is that no model does this job at all. Say exactly what is
   missing (a model of the star that works across surveys and can say what a survey would measure), and
   name the earlier light-curve models in the related work, so a reviewer cannot answer "Astromer exists".
   (AION-1 itself opens with machine learning and calls astronomy a test bed; checked 2026-12-15.)
   The hook (user, 2026-12-15): the result of StarEmbed (arXiv 2510.06200, ICML 2026; the user is an
   author). No time series foundation model beats hand-made features on the class of a variable star
   (hand-made features with a random forest 0.804 macro F1 on 7 classes, Chronos 0.64 to 0.67), all fall
   short on periodicity, the stated cause is uneven sampling, and its future work asks for architectures
   and pretraining data built for irregular time series. Our paper answers that call. It is the turn
   from the science problem to the ML gap (paragraph 3). StarEmbed itself opens with machine learning.
   This makes the StarEmbed protocol a must: our number next to 0.804 (it was parked on 2026-12-15; the
   overlap filter and the missing readouts are still to do). Also read FALCO (Zuo et al. 2025), a
   variable-star foundation model named there.
2. Setup (half a page, see above).
3. Model: encoder, period layer, predictor with a measurement setting, target, loss.
4. What the target may contain: the rule in words, the failed family as evidence.
5. Experiments, three parts, tasks under each: it predicts measurements / it holds a state / the state is
   about the star. Includes few labels and the StarEmbed protocol (7 classes, ZTF g and r, 7:1:2 split,
   four simple classifiers on the frozen output). Ablations are rows in these tables; the rest in the appendix.
6. Applications: the catalogue corrections, the odd stars.
7. Related work: light-curve models, JEPA and SIGReg, neural processes, active sensing.
8. Limits (a named section) and conclusion: one prediction and not a range of futures; periodic stars
   only; the state can be read but not edited; the period layer uses the catalogue period in training.

Notes from the reading:
- The light-curve JEPA paper (arXiv 2606.28446, AAAI 2027) has no predictor: three views (raw, periodogram,
  folded at the Lomb-Scargle period), pulled together, with SIGReg. No forecast, no cross-survey test, and
  its state cannot give the phase. It scores F1 in the mid 70s on StarEmbed: run our readout under that protocol.
- AION-1 has a subsection on survey-to-survey transfer in embedding space. Read it and say how ours differs.
- Forecast: a tuned Fourier fit with the catalogue period reaches 0.71 within 2 errors (`forecast_ceiling`,
  validation, old split), above our 0.64. To do: score against the number of visible points, and give the
  Fourier fit the same period as the model.

### The evaluation rule: three window lengths (fixed by the user on 2026-12-14)

Every final table is given at three window lengths, in days: **100, 250 and 1,000**. Days and not points,
because the time span is the physical quantity: it decides which periods can be found and whether a slow
change is seen. The format is the "lookback length" table of time series papers.

- 100 days: short, like the first season of a new survey. 250 days: the training length, and the link to
  every earlier number. 1,000 days: slow stars, and enough points for sparse surveys.
- The state of a star is the mean over its windows of that length, as before.
- More points in a window than the cap (256): a random subset of 256, as in training. Fewer than the
  minimum (16): the window is not scored.
- The column header of every table gives, per survey and length: the median number of points per window,
  and the share of windows that were scored. A reader sees how sparse each case is.
- ATLAS covers about 700 days in our data, so its 1,000-day column is the whole light curve (footnote).
- Only for the runs after the freeze (final recipe, seeds, union models, baselines); not for every run.
- Outside models keep their own input rule; this rule is for our models.
- The lengths are fixed here, before the mixed-window runs are read. The 1,000-day column is the test that
  can show what training on several window lengths gives: a model trained on 250 days alone has never
  seen such gaps.
- The 250-day numbers of the old cards stay valid as the middle column.
- 500 days is an optional fourth column (user, 2026-12-14). No 365-day column: it is close to 500 days
  with the seasonal gap. In the paper, place the lengths in one sentence: 100 days is about a first season;
  250 days about one observing season, between the first two Rubin releases (six months and one year);
  1,000 days about three years of survey. Check the Rubin release spans before printing them.
- The one mixed-window training run (user, 2026-12-14: one run, keep it if it is better) trains on the same
  lengths: 100, 250, 500 and 1,000 days. Keep it if the 250-day column on ZTF loses no more than 0.02 and
  the 1,000-day column gains clearly on a sparse case (ASAS-SN, CSS). Slow stars (period over 100 days) are
  1.4 % of the training stars (594 of 43,404 in ZTF; 74 in validation), so their score is reported and
  does not decide.

Code: `encode.py`, `card_forecast.py` and `period_windows.py` take `--window`. Still to do: one job that
writes the states at the three lengths and runs the class, period, few-label and Gaia readouts on each,
and the two header numbers.

### Train and test surveys (decided by the user on 2026-12-15, after a proposal of a collaborator)

| | two bands | one band |
|---|---|---|
| train | ZTF, ASAS-SN | CSS |
| test, never seen in training | ATLAS | LINEAR |

This replaces "train on ZTF, ATLAS and ASAS-SN, CSS held out". ELAsTiCC stays as a third unseen test.

- Why (the collaborator, an astronomer who built the data sets): two bands give the colour, and how the
  colour changes over the cycle is physics (pulsating stars change colour, eclipsing stars hardly do). So a
  one-band survey is expected to score lower. With only one-band test surveys, "unseen survey" and "no
  colour" cannot be told apart. And with only two-band training surveys, a one-band survey is new in two
  ways at once. Here each side has one survey of each kind.
- Reading: the drop on ATLAS is the cost of an unseen survey; the drop on LINEAR is that plus one band.
- A control that needs no training: score a two-band survey with one band hidden (ZTF with g only, ATLAS
  with o only), next to the two-band score. It gives the cost of the colour inside one survey.
- To check before the paper calls ASAS-SN a two-band survey: it observed in V first and in g later. Count
  the windows that hold both bands.
- Our input centres each band by itself, so the mean colour is not in the input; the change of the colour
  over the cycle is. One view in five has a band dropped in training, so one band is not new to the model.
- Data: CSS and LINEAR are only in the old folder (`/projects/bfrf/data/PC_matches`: CSS 65,786 / 8,235 /
  8,224 stars in train / validation / test, LINEAR 45,528 / 5,691 / 5,700). They must be built on the new
  split, with the same rule: one star is on the same side in every survey (by Gaia id). The collaborator
  builds them. Old-split and new-split numbers are not mixed.
- The three-survey runs of 2026-12-15 (`enc_ln4pat`, `enc_ln4pact`, `enc_ln4patm` on ZTF, ATLAS, ASAS-SN)
  confirm the recipe. They are not the models of the paper: ATLAS is in their training.

The pretraining-survey ablation (decided by the user on 2026-12-15). Four runs,
ZTF as the base and the two other surveys as two switches:

| run | training surveys | what it adds |
|---|---|---|
| A | ZTF | the base, and the link to every earlier number |
| B | ZTF + ASAS-SN | a shallow, noisy survey of bright stars |
| C | ZTF + CSS | a one-band survey |
| D | ZTF + ASAS-SN + CSS | the model of the paper |

Each run is scored on ATLAS, LINEAR and ELAsTiCC, and inside ZTF. B against A and C against A show what
each survey gives; D shows whether the two gains add up. The same number of steps for all four, so a gain
is from the data and not from longer training. Not planned: runs without ZTF (ZTF is the only survey with
the colour at the same time, and the deepest).

### The same-star analysis of the unseen surveys (decided by the user on 2026-12-18, proposed by a friend)

Why: a lower score on an unseen survey has two possible causes, the survey (bands, noise, cadence) and the
stars (another mix of classes, brightness, periods). On the stars that are in both surveys the stars are the
same, so the gap is from the survey alone. No training: the same checkpoints, scored another way. Every
baseline gets the same table.

Stars (new split, counted 2026-12-18): nearly every star of the unseen surveys is also in a training survey.

| unseen survey | split | stars | also in ZTF | in ASAS-SN | in CSS | in all three |
|---|---|---|---|---|---|---|
| ATLAS | validation | 5,459 | 5,117 | 4,575 | 5,434 | 4,250 |
| ATLAS | test | 5,498 | 5,174 | 4,589 | 5,470 | 4,285 |
| LINEAR | validation | 5,751 | 5,449 | 4,549 | 5,726 | 4,287 |
| LINEAR | test | 5,751 | 5,465 | 4,568 | 5,721 | 4,315 |

The main pair is ZTF against the unseen survey (ZTF is the base of every run A to D). A test-split star was
never seen in any survey: "new survey, new star", the main number. A train-split star was seen in ZTF but
not in the unseen survey: "new survey, known star", reported next to it and never mixed with it.

What is reported, per task (class macro F1, period within 10 %), on the same stars:

1. seen: the score from the star's ZTF light curve.
2. unseen: the score from its light curve in the unseen survey.
3. reference: the score of a model trained on the unseen survey itself (for ATLAS: `enc_ln4pact_s02_isect_atlas`,
   the collaborator's ATLAS model). A sparse survey scores lower even for a model trained on it, so the gap
   from seen to unseen is not all the model's fault.
4. the drop: seen minus unseen, in points and as a share of seen.
5. the share of the reference reached: unseen / reference. This is the cost of never having seen the survey.

The drop is paired (the same stars), so its error bar comes from resampling stars, not from two separate bars.

The readout, two ways, both reported: (a) fitted on embeddings of the seen survey and applied to the unseen
one without refitting (the strict test: do the two surveys land in the same space); (b) fitted on embeddings
of the unseen survey (the encoder is frozen either way).

Alignment before readout (a), four rows (decided by the user on 2026-12-18). The row without alignment always
stays in the table:

| row | what it uses from the unseen survey | called |
|---|---|---|
| none | nothing | the strict test |
| centering: each survey's mean embedding is subtracted | embeddings without labels | unsupervised |
| centering and spread: the spread (covariance) of the unseen survey's embeddings is also matched to the seen one | embeddings without labels | unsupervised |
| rotation fitted on matched stars (the same star in both surveys) | pairs of stars, no class labels | "with N matched stars", NOT unsupervised |

Rules: the mean, the spread and the rotation are fitted on train or validation stars of the unseen survey,
the test stars are only scored; every baseline goes through the same rows; centering assumes the same mix of
stars in both surveys, which holds exactly on the same-star set, so it is done there and not on the full test
set. Reading: if centering alone closes the drop, a new survey costs one mean vector and the structure is
intact; if only pairs help, the model is not survey-free and the paper says so. The rotation row is the
"few-pairs linear alignment" of the parking list. A floor (the score of a readout that knows nothing) is in
the table, and the share of the reference is computed above it: (unseen - floor) / (reference - floor).

Two more numbers that need no labels:
- Same star, same embedding: for a star's ZTF embedding, is the nearest embedding among all stars of the
  unseen survey the same star? Top-1 and top-10 share, next to chance (1 / number of stars). The planned
  figure or small table.
- Period agreement: the share of stars whose period read from the two surveys agrees within 10 %.

Limits to state: the stars in both surveys are the bright, well-measured ones, so this says nothing about
stars only the new survey sees; the full test numbers stay in the paper next to it. The evaluation rule
(three window lengths) holds here too; a star without a window of a length in one survey is left out of
that column in both.

### The fine-tuned row (decided by the user on 2026-12-23)

The user wants a fine-tuned version of our model as a row for the downstream tasks: the whole encoder
is trained on with the labels of the task, starting from the pretrained checkpoint. Until now every row
of ours kept the encoder frozen.

- Start: the pretrained encoder of the fixed recipe. A class head is added and everything is trained
  with the class labels.
- Compare with `bl_sup2` (the same encoder trained with the labels from nothing) and with our frozen
  row. The question: does pretraining and then fine-tuning beat training with labels from nothing.
- The two label-free baselines (`bl_mae2`, `bl_romae2`) are fine-tuned the same way.
- A few-label version (1 %, 10 %, 100 % of the labels).
- Learning rate and steps are chosen on validation stars; test stars are scored once.
- The final score comes from the same class card as every other row.
- Code: the training script trains with labels (`--supervised`) but refuses to start from one of our
  checkpoints. A new option is needed; old recipes must give the same numbers.
- **open**: the head used while fine-tuning (`bl_sup2` uses one linear layer on the window's state; if
  this changes to an MLP, `bl_sup2` is run again with the same head).

### Order of work after the freeze

1. Cross-survey prediction with the models we have (decides the framing).
2. Three seeds of the final recipe on ZTF; the union run without class balance.
3. The survey test (runs A to D of the section above; unseen ATLAS and LINEAR) and the fair table.
4. The cheap tasks: other band, nearest neighbours, surprise.
5. The Cepheid check (result 1); then result 3 if time allows.
6. Baselines from earlier models.

### Parking list (started 2026-12-15)

New ideas go here, not into the work of the week. One fixed slot a week to look at them. An item leaves
the list only by a decision of the user. Nothing here is promised for the ICML paper.

Changes to the model (outside the freeze):
- A larger predictor; the mean token as an extra input of the predictor; a mixture of experts with a router
  on the mean token (a learned template fit). Test first as an add-on on the frozen encoder: same predictor
  two times larger, then the mean token, then the mixture.
- One state vector: a second predictor that answers from the pooled state alone (also closes "no single
  state vector"). The CLS bottleneck is the in-model form.
- A predictor that gives a range of futures, not one answer (needed for transients and for planning).
- Flux input (needed for ELAsTiCC pretraining and for transients). The turning point of asinh. Group targets.
- Class balance and long windows (soft no; simple switches to try again with more pretraining data).

Tests and evaluation, not yet agreed:
- StarEmbed: the overlap filter (test stars that are in our training set, by position within 2 arcsec; the
  star list is on Quest or on Hugging Face), and its four readouts (k nearest neighbours and a plain MLP are
  missing in `few_label`). Parked by the user on 2026-12-15.
- The row with random weights in the few-label tables.
- Anomaly detection (user, 2026-12-14: later; the science memo is its place). Layout as StarEmbed: one
  isolation forest per class on the states, scored on test stars plus the 140 flagged stars (Blazhko RR
  Lyrae, binaries with a drifting period). A quick check on the mean state of `enc_ln4k` and `enc_ln4ka`
  gave about random (AUROC 0.41 to 0.60 inside RR Lyrae, 0.67 inside binaries; preliminary). Not tried:
  the surprise score (the model's own prediction error per window).
- A model trained on ATLAS alone (asked by the collaborator, noted 2026-12-17; the user wants to come back
  to it the same afternoon). It is for the collaborator's other project, not a row of this paper (user,
  2026-12-17), so it does not touch the survey design of 2026-12-15. To settle: a new run on
  `PC_matches_v2/ATLASxPC` with the main recipe, or the three-survey model we already have, which has seen
  ATLAS; and which scaling, once the turning point is chosen.
- A fourth survey as an unseen test. Scope set by the user on 2026-12-10: ground surveys only (CSS, LINEAR,
  PTF, PS1, PGIR); space surveys (TESS, Gaia light curves) are out for now.
- Larger ASAS-SN and ATLAS sets, like the 780k ZTF catalogue of Chen: the ASAS-SN variable star catalogues
  (V and g) and ATLAS-VAR DR1, with their own light curves; or forced photometry at the Chen positions.
- Pretraining our recipe on ELAsTiCC itself, for a fair row against ROMAE and ATAT.
- The planning task: the model picks its next observation.
- The target rule on one data set outside astronomy.
- The leak number of a target (the share of its variance that the measurement setting alone explains).
- Effective rank of the encoder output (from the SADL paper). Few-pairs linear alignment across surveys
  (from the Platonic Reasoning paper).
- Editing the state, with a simulator to say what an edit means.

Science, for later papers:
- Metal content of RR Lyrae stars from few points; a map of the halo.
- Eclipsing binary parameters with a simulator and the frozen state.
- Cepheids and the shape of the disc.
- Giant planets around faint red dwarfs in ZTF: a box search to detect, the model to clean and to rank.
- Similarity search on what the model fails to predict (for rare narrow events).

## ICML plan (agreed 2026-11-03)

### Goal

A light-curve world model trained with a JEPA-based framework, with as few auxiliary losses
as possible: good views should do the work. It must support physical-parameter inference
and forecasting. New ideas that are not in this plan wait until the current phase is done.

### Decisions

- Prediction losses at the **token level only**. No JEPA, invariance or SIGReg terms on the CLS.
  Evidence: J4 is J3b plus the two CLS terms and nothing else; macro F1 fell from 0.586 to
  0.533 (seed spread about 0.01).
- The catalogue period never enters the encoder at inference. Using it to build training
  pairs or masks is allowed.
- Chen labels and periods are not used for training or evaluation. Evaluation is on ZTFxPC.

### Test card (every run)

1. Classification: macro F1, 13 classes, attention probe (`experiments/eval/card_class.py`).
2. Period: log-period R2 and the spectral-peak hit rate.
3. Per-token phase R2 (`experiments/eval/card_phase.py`).
4. Forecasting: share within 2 sigma, 0.5 to 10 days past the window
   (`legacy/project/eval/state_decode_probe.py`, figure `legacy/project/eval/decode_figs.py`).
5. Later: cross-survey retrieval and transfer; physical parameters.

### Where we are (2026-11-03)

| run | what | macro F1 (mean head) |
|---|---|---|
| maew_spec | masked autoencoder + spectral layer + aux | 0.598 |
| J3 | J1 (JEPA + reconstruction 0.5 + aux 0.5) + cross-window next-state add-on, prediction and SIGReg at weight 1 | 0.597 |
| J3b | J3 with lambda 0.05 | 0.586 |
| J4 | J3b + CLS invariance and SIGReg | 0.533 |
| hand-crafted features | (number from the user) | 0.578 |

Forecast decoding of J3 (100 stars, 30 held out, 8,773 forecasts, MLP decoder):
within 2 sigma, predicted state 0.46, no change 0.27, Fourier fit 0.67, the target's own
state 0.97 (the ceiling). The state holds the brightness; the prediction step is the weak part.

The add-on predictor (`legacy/project/dyn.py`, `DynHead`) is a fixed rotation: state = Linear(384 -> 16)
of the token output, 8 pairs rotated by 2 pi k f dt (f = the star's median spectral estimate),
times a damping exp(-g_k dt) from the source CLS. About 31k learned weights; the step itself
is not learned. It can only rotate and shrink the state.

### Phase 1: debug the predictor (first, about 2 weeks) — alive

1a. Diagnostics on the J3 checkpoint, no training (one evaluation job):
- D1: refit the decoder on predicted states. Off the set of real states, or lost information?
- D2: the catalogue frequency in place of the encoder's (evaluation only). How much error comes from f?
- D3: do real states rotate, s(t_j) = R(dt) s(t_i)? Do a star's states form a loop or a Gaussian cloud? By class.
- D4: forecast error by class and by amplitude (the failures looked like peaky stars).

1b. Short training runs from J1, 20k steps (about 3 h each). Code written, not yet checked on a GPU
(smoke job 3521844):
- J3t: targets from the target encoder on the full window, no gradient (`--dyn-target ema`).
- J3t + a likelihood decoder on the predicted state, told the band (`--dyn-decode`, to be upgraded
  from a fixed error to a learned spread and a band input).
- SIGReg off on the states, or SIGReg across stars instead of within a star.
- Rotation off (`--dyn-no-rot`), control.
- J1 + 20k steps with no add-on, control for the extra steps.

If D3 shows that real states do not rotate, change the predictor (a step learned from the CLS,
more harmonics, or a small transformer over state, dt and f) before adding losses.

### Phase 2: find what can be removed (about weeks 2 to 4) — alive

- Top-down from J1: drop one part at a time (contrast, mean penalty, damping, reconstruction,
  aux loss). Includes LeNEPA with no contrast (never tried).
- J1's starting weights were trained with reconstruction and the aux loss, so the final minimal
  recipe needs one run from scratch (about a day) to confirm it.
- The bottom-up floor is the plain token JEPA (`enc_jepa`, 0.63 within 10 % on period).

### Phase 3: cross-survey views (about weeks 4 to 7) — alive

- Data: ZTFxPC, ATLASxPC, ASASSNxPC under /projects/bfrf/data/PC_matches. Each survey's own split.
  Checked 2026-11-03: the splits agree by Gaia DR3 id (no star in train in one survey and in
  validation or test in another).
  ZTF train/validation/test 43.5k/5.5k/5.5k; also in ATLAS 40.6k/5.1k/5.1k; also in ASAS-SN
  15.2k/1.9k/1.8k; in all three (`ZTF-ATLAS-ASASSN-isect`) 15.0k/1.9k/1.8k.
- Views: for a source token, the targets are the star's other windows in the same survey (the
  star can be its own target) plus its windows in the other surveys when matched. Stars with
  no match get the normal views.
- Across surveys the predictor advances by phase, dphi = (t_j - t_i) / P mod 1, with the
  catalogue P (training pairs only). Within a survey it keeps the encoder's own f.
- Preprocessing: fold each matched star's two surveys together at P and keep it as a
  cross-survey pair only if the joint fold is clean (drops stars whose phase does not hold
  over years: long-period variables, spotted stars, period changes). Same-phase positives
  (0.02 cycles) absorb small phase errors. The predictor is told the target's band.
- Loader work: band wavelengths for ATLAS c/o and ASAS-SN V/g, error statistics per survey,
  one time system, pairing by Gaia id.
- ZTF + ATLAS first (40k pairs), then ASAS-SN.
- Tests: retrieval (is a star's ZTF latent closest to its own ATLAS latent?), probe transfer
  (fit on ZTF, score on ATLAS), forecast z-scores per survey.

### Phase 4: physical parameters — choose the targets early

- On disk: Gaia parallax, proper motion and radial velocity (in the data); Gaia-specxPC
  (probably temperature and metallicity, not yet inspected).
- A clean physical test: distances of RR Lyrae and Cepheids through the period-luminosity relation.

### Queue decisions still open (2026-11-03)

- The interactive queue holds J7, J3c, J4c and J4Hami (about 30 h). J4c and J4Hami carry the
  CLS terms the plan drops; proposed: remove them, keep J7 and J3c.
- Submit Phase 1a and 1b once the smoke job passes. Done 11-04: job 3528784 (`legacy/project/jobs/phase1.sh`, one
  4-GPU node, four lanes): D1-D4 on J3, J3b, J4; runs enc_p1_j3t, enc_p1_j3tdec (band + learned spread),
  enc_p1_sig0, enc_p1_sigbatch (SIGReg across stars, no mean penalty), enc_p1_norot, enc_p1_noadd; each then
  eval_encoder.sh and the decoding probe. J4c and J4Hami parked in queue.txt (commented out).
- Added 11-04, job 3529039 (`legacy/project/jobs/phase1b.sh`, second 4-GPU node): enc_p1_nce0 (J3, no contrast),
  enc_p1_mask75 (J3, 70-80 % hidden), enc_p1_fc (masked JEPA in forecast mode, `--forecast-tail 5 30`: the last
  5-30 days of each window hidden, no add-on), enc_p1_fc75 (both). Forecast test of the masked predictor:
  `experiments/eval/card_forecast.py`. On J3 (30 stars, CPU check) its predictor cannot forecast past the
  window: within 2 sigma, recon head 0.10, decoded predicted latent 0.20, window mean 0.12, Fourier 0.54,
  target latent 0.72 (ceiling); latent error / variance 0.99. Expected: J3's predictor only ever interpolated.

### Phase 1 results (11-06)

Warm-start bug: `--jepa-init` copied NOTHING from a JEPA checkpoint (keys carry "context."), so J3, J3b, J4 and
every Phase 1 run trained 20k steps from random weights; J1 itself (50k) also had no init. Fair among
themselves, but "J1 + 20k" was never what ran. Fixed 11-06 (`TokenJEPA.init_from_mae` loads JEPA checkpoints;
copying nothing is now an error).

Add-on forecast (state_decode_probe, 600 stars, 55,753 pairs, within 2 sigma; Fourier fit 0.61):

| run | forecast | class F1 (mean head) | phase R2 of states |
|---|---|---|---|
| J3 | 0.43 | 0.597 | 0.29 |
| J3t (EMA targets) | 0.40 | 0.573 | 0.18 |
| J3t + decoder (band, learned spread) | 0.44 (own decoder 0.45) | 0.560 | 0.24 |
| SIGReg off | 0.45 | 0.570 | 0.43 |
| SIGReg across stars, no mean penalty | 0.39 | (pending) | 0.24 |
| rotation off | 0.24 (= no change) | 0.575 | 0.05 |
| no contrast | 0.40 | 0.605 | 0.26 |
| 70-80 % masking | 0.36 | 0.584 | 0.30 |
| no add-on | - | 0.587 | - |

F1 spread about +-0.01. Diagnostics on J3: D2 the encoder's f is within 2 % of the catalogue for 88 % of stars and
the catalogue f changes nothing (f is not the problem); D1 refitting the decoder on predicted states is worse
(0.36: information lost, not just off the real states); D3 a 4-harmonic function of phase explains only 29 % of
a star's state variance (no loop to rotate); D4 failures grow with amplitude (top third 0.31 vs Fourier 0.49).

Masked predictor in forecast mode (`--forecast-tail 5 30`, card_forecast): latent error / variance drops
from ~1.0 to 0.44, but decoded to magnitude 0.25 within 2 sigma, the same as the window mean (0.22): it
predicts a flat curve (spread 0.21 vs 1.64). The reconstruction head is weak everywhere (in-window error 2.1 vs
variance 2.7).

Decision (11-06): D3 says the states do not rotate, so change the predictor. Option 2 first (the masked
predictor forecasts, no add-on): job 3543932 (`legacy/project/jobs/option2.sh`), all from J1 for real: enc_o2_noadd
(control), enc_o2_fc (tail 10-60 d), enc_o2_fcbig (+ predictor 4 x 384), enc_o2_fcbig_ph (+ phase rope at the
encoder's own f). Option 1 (a learned step in the add-on) is the fallback.

### Option 2 results (11-12)

Ran as four single-GPU jobs (3563719-22). Masked-predictor forecast, last 10 days hidden, 0.5-10 d past the last
visible token, 600 stars (card_forecast; within 2 sigma; window mean 0.22, Fourier at the window's f 0.55,
Fourier at the catalogue f 0.65):

| run | recon head | decoded predicted latent | ceiling | class F1 | period within 10 % | token phase cos / sin |
|---|---|---|---|---|---|---|
| J1 | 0.22 | 0.24 | 0.86 | - | - | - |
| enc_o2_noadd (J1 + 20k) | 0.22 | 0.25 | 0.86 | 0.595 | 0.717 | 0.14 / 0.02 |
| enc_o2_fc (tail 10-60 d) | 0.22 | 0.23 | 0.90 | 0.580 | 0.693 | 0.10 / 0.01 |
| enc_o2_fcbig (+ predictor 4 x 384) | 0.22 | 0.23 | 0.86 | 0.574 | 0.692 | 0.11 / 0.01 |
| **enc_o2_fcbig_ph (+ phase rope)** | **0.67** | **0.63** | 0.93 | 0.562 | 0.674 | 0.12 / 0.04 |

- The phase rope is the fix: the predictor forecasts, beats Fourier at the encoder's own f (0.55) and at the
  catalogue f (0.65). It holds at every gap (0.70 / 0.66 / 0.66 for 0.5-2 / 2-5 / 5-10 d), every density
  (0.56 on the sparsest fifth, 0.72 on the densest; Fourier 0.47 to 0.59) and every class but DSCT (0.36).
- No leak: f comes from the context encoder's spectral layer, which sees only the visible tokens (the target
  encoder is a separate copy and runs first); the rope adds f * t, no magnitude.
- The tokens still carry almost no phase (sin R2 0.04): the phase comes in through the rope, not the latents.
- Cost: class F1 0.562 vs 0.595 for the control, period 0.674 vs 0.717. To check whether this is the
  bigger predictor or the rope.

Missing points inside the window (gap mode, `--gap-share`, job 3579825, J1 / p1_noadd / p1_fc / o2_noadd): without
the phase rope every run scores about 0.5 within 2 sigma when a visible token lies within 0.5 d (same night) and
the window mean (0.22-0.26) beyond that, against Fourier 0.55-0.66: the predictor copies the nearest neighbour.
Same at 10, 30 and 50 % hidden. Gap mode on the option 2 runs: folded into job 3586877.

### Option 3 (11-12): close Phase 1, open Phase 2 with two views

Four single-GPU jobs (`legacy/project/jobs/option3_one.sh LANE`, 3586857-60), all from J1, 20k steps, small predictor
(2 x 192), phase rope at the encoder's own f, no add-on:
- Phase 1 close-out (is the class / period cost of enc_o2_fcbig_ph the bigger predictor or the rope?):
  enc_o3_fcph (tail 10-60 d + rope), enc_o3_ph (rope only).
- Phase 2 views (added 11-12 at a coworker's suggestion; views, not losses, as the goal asks):
  enc_o3_fcph80 (80 % hidden), enc_o3_fcph_pband (a phase band of 0.1-0.3 cycles hidden at the catalogue
  period, then random points to 50 %: `--mask-mode phaseband`, period at training only). Folding at the
  TRUE period matters: at a random period the band is nearly random points for the short-period stars.
  On the 800k the band would use our own period table (712,278 stars), not Chen's.
- New test (card item 4b): phase gap, `card_forecast --phase-gap 0.2`: hide 0.2 cycles at the catalogue
  period (evaluation only) in every cycle of the window; no same-phase point is left to copy. Reference runs
  (J1, o2_noadd, o2_fc, o2_fcbig_ph): job 3586877.
- Next for Phase 2, after option 3 reports (agreed 11-12, not started): LeJEPA-style views at the TOKEN level.
  Per 250-day window, 2 global views (70-100 % of points) and about 6 local views (a 30-100 d stretch, a phase
  band fully or partly hidden, the forecast tail, 70-80 % random); the target of an observation is the mean of
  the two global views' latents; the predictor (phase rope) predicts it from every local view, at kept and
  missing points. Windows per star 8 -> 2 to hold the cost. EMA kept first; then one run with no EMA and
  SIGReg on the token latents. Not LeJEPA's CLS-level loss (J4: CLS invariance + SIGReg cost 0.05 F1).
  Also queued as an idea: a partly hidden phase band (80 % of the band's points).

### Option 3 results (11-16)

Within 2 sigma, recon head; in brackets Fourier at the encoder's own f. Tail = last 10 d hidden (forecast);
gap = 30 % of points hidden at random; phase gap = 0.2 cycles hidden at the catalogue period (evaluation only).

| run | tail | gap 30 % | phase gap | class F1 | period within 10 % |
|---|---|---|---|---|---|
| J1 | 0.22 (0.59) | 0.42 (0.66) | 0.29 (0.44) | - | 0.712 |
| o2_noadd (control) | 0.22 (0.59) | 0.42 (0.67) | 0.29 (0.44) | 0.595 | 0.717 |
| o2_fcbig_ph (tail, 4 x 384, rope) | 0.67 (0.55) | 0.75 (0.65) | 0.58 (0.43) | 0.562 | 0.674 |
| o3_fcph (tail, rope) | 0.65 (0.56) | 0.73 (0.65) | 0.58 (0.42) | 0.582 | 0.674 |
| o3_ph (rope only) | 0.65 (0.59) | 0.74 (0.67) | 0.57 (0.44) | 0.578 | 0.688 |
| o3_fcph80 (+ 80 % hidden) | 0.43 (0.47) | 0.47 (0.57) | 0.44 (0.39) | 0.542 | 0.633 |
| o3_fcph_pband (+ phase band) | 0.66 (0.57) | 0.73 (0.65) | **0.61** (0.43) | 0.575 | 0.678 |

- Phase 1 closed: the rope is the fix (forecast, fill-in and phase gap), and it works with the small predictor
  and without the tail. Most of the class cost was the big predictor (0.562 -> 0.582, control 0.595); the rope
  still costs about 0.015 F1 (1-2 seed spreads) and 0.03-0.04 on period.
- Horizon (tail 60 d, o2_fcbig_ph): 0.70 at 0.5-2 d, 0.67 at 5-10 d, 0.64 at 10-20 d, 0.60 at 20-40 d,
  0.54 at 40-60 d; Fourier (own f) 0.57 -> 0.46; the control stays at the window mean (0.21) at every gap.
- 80 % hidden hurts everything. The phase band helps only the phase-gap test (0.61 vs 0.58).
- Next: the token-level global / local views (above), on the rope recipe with the small predictor.

### Token-level LeJEPA results (enc_le1, 11-20)

enc_le1: no EMA, SIGReg on a 16-d token projection, 2 global + 4 local views, phase rope, spectral aux 0.5,
33,500 steps from scratch. It has no recon head, so the forecast row is the decoder on the predicted latent;
the o3_ph row next to it is the same read-out (not the recon head of the table above).

| run | tail | gap 30 % | phase gap | class F1 (mean / attn) | logP rec10 (attn probe, test) | period within 10 % |
|---|---|---|---|---|---|---|
| o3_ph, predicted latent | 0.60 | 0.67 | 0.54 | 0.578 / 0.563 | 0.749 | 0.688 |
| enc_le1, predicted latent | 0.25 | 0.25 | 0.23 | 0.564 / 0.525 | 0.695 | 0.601 |
| enc_le1, target latent (ceiling) | 0.39 | 0.38 | 0.38 | | | |
| window mean | 0.21 | 0.22 | 0.19 | | | |

- Class F1 is close to o3_ph on the mean-pooled probe (0.564 vs 0.578), further back on the attention probe.
- Period is behind (0.60 vs 0.69). Spectral peak within 10 % of the table period: 0.828 (o3_ph 0.851).
- The forecast fails: 0.25, near the window mean. The ceiling is only 0.39, so the token latents themselves
  do not hold the flux well. It is not only the predictor. Token phase R2 (h, ridge) 0.128 vs 0.152.
- Next (11-20, left the token-only rule of the plan on the user's choice): enc_ls1 = enc_le1 + a star-level
  term after hchen38 (mean-pooled view -> projector 2048-2048-512 -> invariance + SIGReg 0.02).
  Reminder: J4 (CLS invariance + SIGReg on the EMA recipe) cost 0.05 F1.

### Token + star-level LeJEPA results (enc_ls1, 11-20)

enc_ls1 = enc_le1 + the star-level term (weight 1.0, SIGReg 0.02). Same views, steps and batch. Test split.

| run | tail | gap 30 % | phase gap | class F1 (mean / attn) | logP rec10 (attn / mean) | peak within 10 % |
|---|---|---|---|---|---|---|
| enc_le1 | 0.25 | 0.25 | 0.23 | 0.564 / 0.525 | 0.695 / 0.689 | 0.828 |
| enc_ls1 | 0.19 | 0.22 | 0.21 | 0.552 / 0.529 | 0.652 / 0.622 | 0.832 |
| enc_ls1, target latent (ceiling) | 0.31 | 0.34 | 0.34 | | | |
| window mean | 0.21 | 0.22 | 0.19 | | | |

- The star term did not help. Class F1 is the same within the seed spread (mean probe 0.552 +- 0.018).
- Period by the probe is worse (0.65 vs 0.70). Token phase R2 (h, ridge) 0.117 vs 0.128.
- The forecast is at or below the window mean, and the ceiling fell (0.31 vs 0.39): the token latents hold
  the flux less well than in enc_le1.
- The first job died of GPU memory at step 7,400 (fragmented pool); fixed with expandable_segments.

### Cross-survey JEPA: where the ICML plan stands (11-24)

**Goal (unchanged, now stated for the submission):** a light-curve world model trained with JEPA, across
surveys, for ICML. The JEPA runs already give usable period and class numbers, though not the best we have:

| run | class F1 (mean / attn, test) | spectral peak within 10 % | forecast tail (predicted latent) |
|---|---|---|---|
| enc_o3_ph (EMA + recon head, the best in hand) | 0.578 / 0.563 | 0.851 | 0.60 |
| enc_le1 (LeJEPA, token level) | 0.564 / 0.525 | 0.828 | 0.25 |
| enc_ls1 (+ star term, mean pool) | 0.552 / 0.529 | 0.832 | 0.19 |
| enc_le2 (dense global views, CLS star term) | 0.526 / 0.512 | 0.845 | 0.22 |

The window mean scores 0.21 on the forecast, so no LeJEPA run forecasts yet.

**What was found (11-23).** The token-level SIGReg was applied in a way that leaves a shortcut. It pools all
tokens of a batch, so it tests the spread across stars only. `experiments/eval/token_spread.py` (job 3664318),
in the 16-number loss space, with 15 % of the points visible:

| run | share of token variance inside a window | brightness read from the token (R2) |
|---|---|---|
| enc_le1 | 0.003 | 0.001 |
| enc_ls1 | 0.003 | 0.000 |
| enc_le2 | 0.46 | 0.000 |
| enc_o3_ph | 0.44 | 0.83 |
| enc_j1 | 0.59 | 0.82 |

enc_le1 and enc_ls1 give every token of a star the same code. enc_le2 has spread inside a star but no
brightness in it (what it holds instead was not tested; time is the likely answer). The encoder output
(384 numbers) still holds the brightness in every run (R2 about 0.98). The cause: the targets are learned
and free, so the prediction loss pulls them to whatever is easy to predict.

**The fix being tested: the tied target** (`--target-tied`, commit 3d2cc29; read by hand and its 13 tests
pass, the two automated reviews were cut off). The target of a point is a small network on the point's own
brightness and error, nothing else. SIGReg is on these targets. The prediction loss counts only points the
predicting view did not keep. No EMA, no reconstruction head. Runs in the queue: `enc_lt1` (3672487, enc_le1 +
fix), `enc_lts1` (3672488, + star term), `enc_lt2` (3672489, dense global views). To watch: the error of a
star's points is nearly constant, so part of the target is easy to predict; and the target is low-level, close
to reconstruction in a learned code.

**Changes to the decisions of 11-03.**

- "Token level only" no longer holds. The user chose (11-20) to add a star-level term after hchen38's
  cross-survey LeJEPA (`experiments/star.py`), and the cross-survey design below is a star-level loss.
  The token-level loss stays for the forecast (the world-model part).
- The user's preference: no EMA and no reconstruction head.

**The cross-survey design (user, 11-23).**

- One input is two time series of the same star. Two ways to pick the pair: two surveys; or the same survey
  at two different times. Each series gives 2 global views (about 512 days) and 4 shorter local views. Views
  are made by masking for now; other ways later.
- One predictor (a mixture of experts) maps every view into a shared space, whatever the survey. The
  invariance loss is there, like the prediction loss.
- The predictor is conditioned on the wavelength and on measured survey features (typical gap, typical
  error, number of points). NO learned survey ID: an unseen survey has none.
- Train on ZTF and ASAS-SN, test on ATLAS (`/projects/bfrf/data/PC_matches/ZTF-ATLAS-ASASSN-min2`; 15,155
  train stars have both ZTF and ASAS-SN). More surveys are on disk (see `docs/PLAN-PERIOD.md`, step 5).
- Test-time vector: the encoder output for ZTF and ASAS-SN (the shared-space vector is scored too, to
  compare); the shared-space vector for ATLAS.
- The main risk: with a predictor the encoder itself is not forced to be survey-free; with no predictor the
  code keeps only what both surveys see. So "predictor or not" is a key experiment (runs 4 and 5 below).

**Baselines, simplest first.**

| # | run | what it tells |
|---|---|---|
| 0 | hand-made features + random forest on each survey separately; also fitted on ZTF + ASAS-SN, tested on ATLAS | the floor without a deep model |
| 1 | the ZTF-only encoder (enc_o3_ph) on ATLAS, no new training | the size of the survey gap |
| 2 | same recipe trained on ZTF and ASAS-SN pooled, no pairs | what mixing the data gives |
| 3 | star-level loss, same-survey pairs only, no predictor | what the star-level loss gives |
| 4 | + cross-survey pairs, no predictor | whether plain invariance is enough |
| 5 | + a plain predictor conditioned on wavelength | whether the predictor helps |
| 6 | the mixture-of-experts predictor | whether it beats the plain one |
| C | an encoder trained with ATLAS included | the ceiling |

Scores on ATLAS test stars: class F1 and period with the probe fitted on ZTF + ASAS-SN only; retrieval (is
a star's ATLAS code closest to its own ZTF code); a survey probe (can the survey be told from the code).

**State of the code.** `--surveys`, latent caches per survey, `experiments/eval/card_xsurvey.py`, the
hand-feature baseline `rf_xsurvey.py` and the job `experiments/jobs/xsurvey.sh` are committed (f1a0d4e).
Their review was cut off, so they are NOT reviewed and NOT yet run on real data. Baselines 0 and 1 need only
this code. The paired training (two series per input, 512-day views, the conditioned predictor) is not started.

**Next for ICML.** (1) Read the tied-target runs when they finish: forecast, token spread, class, period.
(2) Review and run the cross-survey evaluation: baselines 0 and 1. (3) Build the paired training and run 2 to 6.

# Older plan: period and phase (2026-10-07 to 2026-10-28)

### Where we are

- The 250-day wide encoder with the spectral layer is the best encoder (`project/runs/maew_spec`):
  period within 10 % 0.79, within 1 % 0.72 on 5,346 validation stars; with the fine search
  0.77 within 0.01 %; with candidates 0.80. Artifact: https://claude.ai/artifact/JoubE7CVCj2KSB1QtGzwub
- The frozen latent holds no phase. Placing a light curve in time needs the period to
  1e-4 and the phase, which the encoder does not store (2026-09-30 and 2026-10-01 results).
- The whole-curve template run of 2026-10-09 (`enc_longspecwtpl`) learned to copy the nearest
  seen point and nothing else: it explains 0.8 of the smooth target within 0.1 cycle of a seen
  point and 0.03 beyond 2 cycles. Its queries were drawn in days (up to 30 d), which is more
  than 5 cycles for 97 % of the training stars (73 % have periods under 0.5 d), so the loss
  gave no partial credit for a rough period. The targets themselves are sound (template
  against observations 0.15 mean squared error per window, template loss lower than the
  observed-target loss).

### The roadmap (agreed 2026-10-07, revised 2026-10-09)

| step | what | status |
|---|---|---|
| 0 | a period for every star of every split (`project/results/period_table_spec/periods.csv`, 53,307 stars: sharpened catalogue, model, model + search, candidates, verdict) | done 2026-10-08 |
| 1 | teacher-forced phase learning: smooth whole-record templates on the table's periods as targets, with query tokens at any time | alive, reshaped (items A to E below); first attempt with day offsets failed, see above |
| 2 | a bottleneck so the pooled latent must carry period and phase | parked until step 1 works; the stage-1 bottleneck of 2026-09-28 never learned a period |
| 3 | a student that infers its own period, distilled on the teacher's outputs | alive, after step 1 |
| 4 | the world model conditioned on the time gap (copy the right phase point forward) | alive, after step 3 |
| 5 | scale to the 800k-star Chen set: our own period table (done, 712,278 stars), then pretraining with the auxiliary loss on our own periods | started 2026-10-19: cache job + 9 links of the base recipe (`chen_spec`) on the chain; the rope/cycle fine-tune follows from that checkpoint |

### Items added 2026-10-09 (step 1, the revised recipe)

- **A. Queries in cycles, not days.** `--query-cycles LO HI`: the offset of a query from a seen
  point is drawn log-uniform in cycles of the star's table period, between 0.1 and a cap that
  ramps from LO (5) to HI (a few hundred) over training. A `--query-random-share` puts a share
  of the queries at random times in the window, so the query layout does not reveal the period
  (the shortcut to guard against: the largest offset in a window would otherwise be about cap
  times the period). The day-based `--query-delta` stays as a flag but is no longer the plan.
  Status: built 2026-10-09 (`--query-cycles`, `--query-cycles-min`, `--query-random-share`; `templates.sample_queries_cycles`).
- **B. Warm start for the masked autoencoder.** `--init project/runs/maew_spec/mae.pt`: start
  from the encoder that already knows the period, keep its spectral auxiliary loss (weight 0.5)
  so the period is not forgotten while the cap is low. Status: built 2026-10-09 (`--init`, `common.warm_start`).
- **C. Phasor features at the model's own period.** The spectral layer's soft peak gives a
  period estimate from the observations alone; every hidden and query token gets sine and
  cosine of its time at that frequency and a few harmonics, so "copy the right phase point" is
  a lookup rather than modular arithmetic the decoder has to invent. Label-free at inference.
  Status: built 2026-10-09 (`--phasor H`, `romae_lc.model.PhasorFeatures`, zero-initialised map; the checkpoint carries it).
- **C2. The phase rope (2026-10-12).** cycph came out identical to cyc: its phasor map was pulled to zero by weight
  decay before the decoder found a use for it. Two fixes: the map now has no weight decay and a settable start
  (`--phasor-init`), and the stronger mechanism `--phase-rope H` puts the phase in cycles at the encoder's own
  frequency on a rotary axis of the decoder, so same-phase tokens line up in attention with nothing to learn.
  Both are being compared on the sine test (`sine_test10k_rope`) before a real-data run.
- **C3. The estimator (2026-10-16).** cycrope on real stars: the rope works exactly as on sines wherever the
  frequency it gets is within 0.05 % (0.97 to 20 cycles, 0.88 at 20 to 100), and the soft-peak estimate reached
  that on only 3 % of windows. The local centroid around the argmax reaches it on 66 % (median error 0.011 %).
  `--phase-freq local`; cycrope2 queued. The remaining ~30 % of windows pick an alias or harmonic as the top
  peak: the next estimator step is a fold check among the top peaks inside the model.
- **D. The experiment.** 250-day setting (where the encoder works), warm start + cycle
  queries, with and without the phasor features; the period probe at every eval shows whether
  the period is kept and sharpened; the explained variance of the template against the
  distance in cycles (the replay of 2026-10-09) is the learning curve to watch.
  Status: cyc done (reach ~20 cycles on real stars, probe 0.808/0.733); cycph done but inert (see C2); next real-data run = the winner of the sine comparison. Originally submitted 2026-10-09 evening on ghx4 as `cyc` (job 3351435, probe 3351436) and `cycph` (job 3351437, probe 3351438): random masks, cap 5 -> 300 cycles, 50k steps; results in `project/results/period_enc_cyc[ph]`, training logs in `project/runs/enc_cyc[ph]/log.jsonl` (`query_cap_cycles` per eval).
- **E. Fall back to the observations where the template is poor.** Rotators and long-period
  variables are only roughly periodic; a fixed wave is a bad target for them (the model
  explains only 0.2 of their targets even within half a cycle). Use the template's R2 as the
  gate (`--target mix --template-min-r2`), not the model's error. Status: alive, to decide.
- **H. The sine test (2026-10-11).** `legacy/project/sine_test.py` + `legacy/project/jobs/sine_test.sh`: clean sinusoids (random or
  regular sampling, log-uniform periods 0.05 to 50 d), the same encoder, block masking and decoder at a small
  size; variants plain / phasor at the model's own frequency / oracle phasor at the true frequency, plus regular
  sampling, a second harmonic, noise, and no label in the spectral auxiliary loss. Answers two questions:
  how far in cycles the decoder can predict, and the shortest period the model recovers (with the peak width
  in grid steps next to it). Status: first pass done 2026-10-11 (plain = copier, 0 beyond 2 cycles with the frequency found; phasor at the model's
  own frequency = 0.86 at 30 to 100 cycles and 0.64 at 100 to 300, every period from 0.12 d; the limit at both ends is the
  grid step; the transition to using the feature was late or missing in 4 of 5 phasor runs with a zero-start map ->
  map now starts small, 10k-step rerun queued as `sine_test10k`).
- **I. Short periods and the grid.** Model alone within 10 %: 0.82 to 0.87 for 0.2 to 0.5 d, 0.11 to 0.28
  below 0.2 d (46 stars; the misses are not aliases). Peak width below one grid step under 0.125 d, and only
  200 delta Scuti in training. Fix: `--spectral-rel 2e-4` (twice the cost) and the 800k set. Status: parked.
- **F. Artifact to-do.** Push the search budget below 772 trials per star (narrower windows,
  coarser grid) to find where model + fine search breaks. Status: alive, not started.
- **G. Whole-curve windows.** The 2,000-day window loses the period even with observed targets
  (0.57 within 10 %). Hypothesis, unverified: the spectral grid step (0.05 %) was sized for
  250-day windows and undersamples the narrower peaks of a 2,000-day baseline; the test is
  `--spectral-rel 1e-4` (five times the layer's cost). Status: parked; 250-day windows for now.

### Runs in the queue (ghx4 batch, all pending on priority as of 2026-10-09 evening)

| job | what | status |
|---|---|---|
| maespec50 | 250-day wide spectral MAE at 50k with the block-plus mask, the control for the JEPA runs | alive |
| jepainit, jepahyb | token JEPA warm-started from maew_spec; JEPA plus a reconstruction head | alive (the JEPA comparison the PIs asked for) |
| gruode | the collaborators' GRU-ODE encoder (RNNODEEncoderV2) in our pipeline, same objective and probes | alive; moved to the head of the interactive chain 2026-10-11 (user); its throughput benchmark (`legacy/project/eval/runtime.py --ckpt project/runs/enc_gruode/mae.pt --batch-sweep`) comes after the probe |
| cyc, cycph | the cycle curriculum pair (item D) | alive, submitted 2026-10-09 |
| jepaclean, jepacleanshort, longspecwtpl2 | template runs with queries in days | cancelled 2026-10-09 (superseded by A to C) |

### Other open items

- Delta CPU job for the StarEmbed hand-crafted baseline (`legacy/project/jobs/delta_cpu_starembed.sh`,
  now installs its own x86 environment): submit from the Delta login node. Alive.
- `git push origin main` from the user's shell (the job shell has no GitHub credential). Alive.
- Rerun the phase-decoder ladder with the model's periods instead of the catalogue. Parked.
- Reconstruction demo on finished whole-curve runs; runtime, quantisation and sweep tables on
  the artifact. Optional.
- Classification: the random-forest benchmark is done (13 classes, 5 seeds: latent macro F1
  0.577 against our hand features 0.416); the StarEmbed baseline waits on the Delta job. Alive.

### Dropped on 2026-10-09, and why

- Query offsets in days as the curriculum: 30 days is 100 cycles for an RR Lyrae and a tenth
  of a cycle for a long-period variable; cycles put every class on the same curriculum.
- Continuing training only on the samples with low explained variance: those are the
  far-in-cycles tokens of short-period stars, already most of the loss and flat for 50k steps;
  selecting them adds no signal and also selects the unlearnable targets.
- Per-window template fits (degenerate fits, loss spikes): replaced by whole-record fits
  (2026-10-09, done).
- The observed-target twin of the whole-curve run: cancelled 2026-10-08.
- Token JEPA alone as the way to period precision: run 1 reached 0.63 within 10 % and 0.13
  within 1 %; the objective is satisfied by a rough period. Kept only as a comparison.

### Clean-up of the repository (started 2026-10-19)

Order agreed with the user: record first, remove later; no code moves while
the 800k pretraining chain runs from this working tree.

1. **done 2026-10-19** — the record: `docs/EXPERIMENTS.md` (one row per run
   and result folder with recipe, headline number and verdict) and
   `docs/CODE-MAP.md` (one line per file with a proposed status); git tag
   `pre-cleanup-2026-10-19`.
2. open — secure the paper's evidence: copy the checkpoints and result
   folders listed in the ledger's section 5 to one archive under `/work`
   with a manifest; list the rest for the user before anything is removed.
3. open — move the world-model line and the rejected ideas to
   `project/archive/` (code, jobs, tests), in a separate checkout, merged
   between chain links; delete after a month if nothing missed them.
4. open — make it usable by others: one entry README with the commands that
   reproduce the main table, data and output roots behind one config, CPU
   tests in GitHub Actions.
5. open — split `project/common.py` last.

### JEPA variants with the aux loss (proposed 2026-10-26)

Facts behind the plan. The aux loss (cross-entropy of the spectral layer's
logits on the catalogue period's bin, training only) is the biggest win in
the ledger: 0.852 / 0.838 / 0.828 / 0.746 within 10 / 1 / 0.1 / 0.01 % on all
validation stars, against 0.72 / 0.19 (pooled) without it. The JEPA runs never
had it. No encoder holds the phase per token (token-phase probe 10-26: the
context part of the phase is at 0.07 R2 at best). Dennis's synthetic test bed
(lcjepa.py) shows what puts the phase into a state: a predictor told the time
gap and the clock speed, targets that change within a star, and a same-star
contrast; plain LeJEPA and masked latent prediction with SIGReg did not.

Every variant keeps the wide encoder, the spectral layer, the aux loss at 0.5
and 250 d windows, and is scored the same way: the spectral-peak hit rate on
all validation stars (period), the per-token phase probe's sine column (the
context part of the phase on real stars), and the predictor's own hit rate.

| id | name | recipe | code | asks |
|---|---|---|---|---|
| J1 | JEPA + aux | token JEPA (EMA target), reconstruction 0.5, aux 0.5, 50k, batch 64 (the `enc_jepahyb` recipe plus the aux) | none | does the aux give JEPA the autoencoder's precision? |
| J2 | NEPA on the autoencoder | `maew_spec` warm start + the dynamic-state add-on (`--dyn 8`: rotation predictor at the spectral clock, same-window contrast, SIGReg in time), 20k; frozen-encoder control first | done, queued (`enc_dynfz`, `enc_dyn`) | can the contrast put the phase into the tokens? |
| J3 | NEPA on JEPA | J1 + `--dyn 8`, warm-started from J1, 20k | none | same, on a latent-prediction encoder |
| J4 | LeNEPA | J3 + LeJEPA's static part: the CLS pulled together across a star's 8 windows and SIGReg on the CLS across the batch | about 20 lines (`--cls-inv`, `--cls-sig`) | does the static code get cleaner without losing the phase? |
| J5 | SIGReg in place of the EMA | masked latent prediction regularised by SIGReg (the test bed's `mjepa`) | some | control only; it was the worst variant in the test bed, run only if J1 fails |
| J6 | cross-window pairs | pairs across a star's windows (`--dyn-cross`); now part of J3 and J4, see below | window starts in the batch | done 10-26 |

Order: J2 (in the queue), then J1, J3, J4. Each is 2 to 3 links of 2 h;
about ten links in all.

Update 10-26 (after J2). The unfrozen add-on on the MAE (`enc_dyn`) reached a predictor hit
rate of 0.32 but the per-token phase probe hardly moved (sin R2 0.07 to 0.10). Inside one
window a token knows its time since the window start, so a state that is a clock at the
spectral frequency passes the within-window test without any light-curve content. J3 and J4
therefore use `--dyn-cross`: the source token is in one window, the target in ANOTHER window
of the same star, and the negatives are the star's tokens outside the source window. Gaps stay
short (0.5 to 30 days): over a gap the predicted phase drifts by f dt times the relative
frequency error, which is a full cycle over 300 days for a 0.3-day star at 0.1 %. Overlapping
windows (`--advance 0.5 1.0`) make such pairs common, and an observation that sits in two
windows gives a dt = 0 pair whose two states must agree. Check on hand-made states: true phase
states hit the target 97 % of the time, a window clock 0 %.

## Tied-target runs: the shortcut moved (11-27)

enc_lt1, enc_lts1, enc_lt2 finished. Class F1 (mean) 0.534 / 0.538 / 0.539; peak within 10 % 0.829 / 0.830 /
0.845; forecast (tail, within 2) 0.16 / 0.23 / 0.14 against 0.21 for the window mean. The forecast did not
come back.

Token spread (job 3687705, `experiments/results/token_spread_lt.json`): the target `t = tied(values)` has a
within-window share of variance of 0.12 and a brightness R2 of 0.00 in all three runs (std 0.74). The value
row of a point is (magnitude, error). A probe of the three saved target networks: 99.8 % of the target's
variance follows the error and 0.2 % the magnitude. The error is almost the same for every point of a star.
So the target is again one code per star, the predictor reaches R2 0.97 for free, and SIGReg is satisfied
across stars. (An earlier version of this note blamed band features. That was wrong.)

Fix (11-28): `--target-input mag`. The target network reads only the magnitude, and the target is 1 wide
(a function of one number can match a 1-number Gaussian exactly). New log number `lejepa_tied_within`: the
share of the target's variance inside a window (0 = one code per window). Recipes `enc_lm1`, `enc_lms1`,
`enc_lm2` = the lt recipes with these two settings. Note: the loss is now close to "predict the Gaussianised
brightness at a hidden time", in latent space and with no reconstruction head.
