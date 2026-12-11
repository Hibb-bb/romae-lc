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
| Filler: content that looks random, only to please SIGReg | Not seen yet | SIGReg falls while `lejepa_pred_r2` falls too | Lower SIGReg weight; check the probes |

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

## 5. Things that look like model faults but are not

- The class mix is 72 % eclipsing stars. A mean score follows that class.
- Two splits do not compare (old and v2). A score on one says nothing about the other.
- A window holds at most 256 points. A longer window is the same points spread thinner, not more points.
- The forecast masks use torch's random state, which no script seeds. Scores move a little between runs.
- A checkpoint from the other machine stores a data path that does not exist here. Pass `DATA=`.
- Two runs with the same score to four digits: check that they did not read the same file.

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
