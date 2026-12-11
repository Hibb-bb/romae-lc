# How we debug this model

Notes from the variable-star work (to 2026-12-10), written so that the transient work can start from them.
Each point says what we did, why, and where the tool is.

## 1. Rules that saved us time

1. **One change per run.** Every recipe differs from its parent in one thing. A recipe with the letter `x`
   is its parent without the error input (`enc_ln2` / `enc_ln2x`). With such a pair, one test tells what
   the change did. When we changed two things at once (B, C, D on a new SIGReg), we could not say which
   one cost the forecast.
2. **A 60-step GPU check before every long run** (`experiments/jobs/smoke.sh`). It shows the step time,
   NaN, and the first values of the log numbers. The queue wait is about a day, so a run that dies at
   step 1 costs a day.
3. **A toy CPU run in the tests** for every new option (4 steps on made-up stars). It catches shape and
   option errors before the GPU check.
4. **Old recipes must give the same numbers, bit for bit, after new code.** A test checks it. Then the
   runs already in the queue stay valid.
5. **Choices on validation stars. Test stars once, at the end.**
6. **A number without a reference means little.** Every score gets a floor (a guess), a classical tool,
   and a ceiling (the best that can be reached). See section 4.

## 2. Shortcuts we met, and how each was found

A shortcut is a way to make the loss small without learning the light curve.

| Shortcut | How it showed | Log number that catches it | Fix |
|---|---|---|---|
| One code per star: the target is the same for every point of a star | The loss fell, the probes did not move | `lejepa_target_within` (share of the target's variance inside a window): 0.003 | SIGReg inside each window, not over the batch |
| The target is a function of time only (the predictor is told the time, so this is free to predict) | Brightness could not be read from the target | `lejepa_target_time_r2` high, `lejepa_target_mag_r2` near 0 | Remove what makes it cheap; watch both numbers |
| The target is filled with the error (almost the same for all points of a star) | Same as the first row | `lejepa_target_within` | Targets from a pass without the error; or no error at all |
| Predicting a point the view can see (a copy) | Prediction loss very low at once | `lejepa_hidden_share`, `lejepa_pred_r2` | The loss counts only hidden points (`pred_hidden`) |
| The error as a brightness gauge: the scaling removes mean and amplitude, the error brings them back | Found late, by the Gaia reads | Gaia reads with and without the error | `--norm asinh` (keep the amplitude), then test without the error |
| The target is the time of the point, after the error fix too (`enc_le3`): the target point is encoded together with the other points, so the encoder knows when it was taken | Time read 0.89, brightness read 0.08, `pred_r2` 0.985 (a copy) | `lejepa_target_time_r2`, `lejepa_target_mag_r2`, a `pred_r2` near 1 | The lone-point target (`--target-alone`, `enc_le4`): the target of a point is the encoder run on that point alone, with no time and no error |
| The targets shrink to 0: the prediction loss falls with their size (first `enc_le4` run) | `lejepa_pred` 0.000, `pred_r2` below 0, SIGReg stuck at 2.01 | `lejepa_pred_std` falling to 0, a SIGReg that never leaves 2.0 | Targets set to mean 0 and spread 1 over the batch (`target_norm`) |
| The target is the band: a lone point knows its band, and the predictor is told it | Not a fault so far (read 0.05 to 0.15 in the short run) | `lejepa_target_band_r2` high with a low brightness read | Take the band from the lone point too |
| Filler: content that looks random, only to please SIGReg | Not seen yet | SIGReg falls while `lejepa_pred_r2` falls too | Lower SIGReg weight; check the probes |

**The rule behind the time shortcut: the target must be encoded without seeing what the predictor is told.**
The predictor is told where the hidden point sits in time. If the target pass can see that too, the target
fills with it and the predictor copies it. This holds for any JEPA on time series. Masks do not help: a mask
leaves every time as it was. Two separate windows (t and t + h) close it too, but on sparse data the phase
cannot be carried across the gap, so only fixed facts of the star are learned (the M1 fault).

What to take from this: **for every new loss term, ask "what is the cheapest way to make this small?" and
add a log number for that way before the run.** Each row above cost one or more full runs, because the
number was added only afterwards.

## 3. Log numbers to read first

| Number | Good | Bad |
|---|---|---|
| `lejepa_pred_r2` | Rises above 0 and keeps rising | Stays at 0 (the predictor gives the mean), or falls |
| `lejepa_target_within` | Far from 0 | Near 0: one code per star |
| `lejepa_target_mag_r2` | High | Near 0: the target holds no brightness |
| `lejepa_target_time_r2` | Low | High with low brightness: time shortcut |
| `lejepa_sig` | Falls slowly (about 2.0 at step 100 is normal) | Stuck, or falls with `pred_r2` |
| `lejepa_pred_std` | Grows toward the target's scale | Falls toward 0: collapse |
| `lejepa_period_hit*` | Rises | Flat: the spectral layer does not learn |

**The log numbers are running averages that restart at every evaluation** (every 2,500 steps). A number at
step 2,400 is the mean over steps 0 to 2,400; at step 2,600 it is the mean over 100 steps. So every number
seems to jump at 2,600, 5,100, 7,600. Read the rows just after a restart: they are the clean ones. A fault
that starts at step 1,500 shows fully only at 2,600.

The straight-line reads (`*_r2`) miss information that is stored in a curved way (time as waves). So a low
value does not fully rule a thing out. A high value does prove it is there.

## 4. Tests that tell us where a limit comes from

| Question | Test | Tool |
|---|---|---|
| What does the latent know? | Straight-line reads of the star latent against Gaia DR3 tables (shape numbers, eclipse depths, mode, amplitude, colour). Three reads: the latent, period and class only, both. | `experiments/eval/gaia_probe.py`, tables in `/work/hdd/bfrf/hibb/gaia_vari/` |
| Does an input matter, and for what? | The same reads on the pair with and without that input | the same |
| How good can a forecast be at all? | A Fourier fit at the catalogue period, with 4 to 128 harmonics, on the window, the past, and the whole light curve | `experiments/eval/forecast_ceiling.py` |
| Does more data in the window help? | The forecast card at several window lengths | `card_forecast.py --window`, `jobs/forecast_windows.sh` |
| Which window lengths help the period? | The period benchmark for each mix of lengths | `jobs/period_whole_mixes.sh` |
| Is a gain real or from one class? | Every score by class | all cards have `by_class` |

Things these tests showed that we had wrong before:

- The forecast score of 0.65 looked far from 0.95. The best strictly periodic fit reaches only 0.70: the
  stars are not periodic at the level of their error bars. **Find the ceiling before trying to close a gap.**
- "The error helps" was true, but for the wrong reason. Shape numbers are the same with and without it.
  **When an input helps, find out what it carries before keeping it.**
- A constant shift of the forecast (mean z of +0.5) hid inside a fair-looking score. **Look at the mean
  error, not only at the share within 2 errors.**
- A score per point is not a score per star. 0.65 of the points can mean a third of the stars.

- A healthy run and a failed one can look alike for 500 steps. A short run on the interactive partition
  (`BUDGET=2700`, the full learning-rate plan, stopped early, `OUT` in scratch, `EVAL=0`) shows a shortcut in
  45 minutes. It shows that a shortcut is avoided, not that the model is good: that needs a full run.
- The wandb site can be down for minutes and end a job at the start. `WANDB_MODE=offline` for short runs.

## 5. Things that look like model faults but are not

- The class mix is 72 % eclipsing stars. A mean score follows that class.
- Two splits do not compare (old and v2). A score on one says nothing about the other.
- A window holds at most 256 points. A longer window is the same points spread thinner, not more points.
- The forecast masks use torch's random state, which no script seeds. Scores move a little between runs.
- A checkpoint from the other machine stores a data path that does not exist here. Pass `DATA=`.
- Two runs with the same score to four digits: check that they did not read the same file.

## 5b. Views, direction in time, and causal attention

- **Our views do not teach invariance directly.** There is no term that makes two views of a star give the
  same latent (the star term is off). The views only decide what is seen and what must be predicted.
- **The direction in time comes from what a view sees, not from the attention.** A view with only the past
  that predicts a later point is a forecast. A view with points on both sides fills in. The loss is the same.
- **Causal attention is not needed**, also not for alert streams. The state "now" is the encoder run on the
  points so far; every point in the input is in the past. A new alert means one more pass (under 1 ms per
  window, about 18 ms for a whole light curve). Causal attention would only save computing, and it costs
  quality: every point may only look back, which hurts where the whole window is folded together (period).
- **What alert use does need:** (1) views that hold only the past, in training, so that a light curve that
  stops early is something the model has seen; (2) the scaling from the past only (`--norm-days`); today the
  median comes from the whole light curve.
- **The global views do not predict** (`views_predict = "local"`). Under the prediction loss the encoder
  never sees a full window, only a 60 to 200 day stretch at half density. With the lone-point target the
  global views no longer make the targets either: they feed the period layer and little else. Not tested:
  one global view, and global views that predict too.
- **No view has been tested by taking it out.** Band drop included.

## 6. For the transient stage

What will differ, and what to prepare:

1. **Past and future do not look alike.** For a periodic star, filling a gap and forecasting are nearly the
   same task. For a supernova they are not. Add a view that sees only the early part and predicts the
   later part, and score it apart from gap filling.
2. **There is no catalogue period.** The spectral loss has no label. Check first what the spectral layer
   does on a light curve without a period (a flat spectrum, high entropy), and that it does not invent one.
3. **The error will matter again.** A faint detection and an upper limit are mostly error information, and
   there are few points. Rerun the with / without pair there; do not carry the variable-star answer over.
4. **The scaling.** A transient has a quiet level and one event. The median is the quiet level, which is
   good. The amplitude must stay (`--norm asinh`), or a faint event and a bright one look the same.
5. **New shortcuts to expect.** The time since the first detection gives away the phase of the event. The
   number of points gives away the brightness (bright events are followed longer). The season gaps give
   away the sky position. For each, add a log number or a control run before the first long run.
6. **The ceiling test needs a new reference.** Not a Fourier fit, but a template fit or a simple
   rise-and-decline curve. Build it before reading any forecast score.
7. **Mixing with variable stars.** Keep the variable-star probes (period, class, Gaia reads) as a check that
   the old skills stay while the new data come in.
