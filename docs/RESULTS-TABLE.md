# The results table

One flat table holds every result number with its labels. The paper tables and the results page read
this table and nothing else. The cards keep writing their own JSON files as before.

## How it is made

```
python -m experiments.eval.collect --machine delta --runs <folder with one folder per model>
python -m experiments.eval.collect --merge
```

- The first line reads every JSON file under `experiments/results/` and every `test_card.json` in the run
  folders, and writes `experiments/tables/<machine>.csv`. It needs only plain Python (no torch, no pandas).
- Each machine writes its own file, so two machines never edit the same file. The `<machine>.csv` files are
  the ones to commit.
- `--merge` joins them into `all.csv` and `all.js`. These two are built files: do not commit them. The same
  number from the same file on two machines is kept once (the newer copy).
- A file that is not understood is listed in `<machine>.skipped.txt`. Nothing is dropped in silence.

## One row is one number

| column | meaning |
|---|---|
| `run` | folder name of the trained model |
| `method` | Ours / RoMAE / RoMAE + Period Loss / Supervised / "..., fine-tuned". Derived from the run's settings; empty if the run folder was not found |
| `finetuned` | 1 if the run started from another checkpoint and was trained on with labels |
| `recipe` | recipe file of the run |
| `steps` | training steps of the checkpoint that was scored |
| `seed` | pretraining seed |
| `train_surveys` | surveys the model was trained on, joined with `+` |
| `split_version` | `new`, `old` or `unknown`: which split of the stars the data holds. **Never compare old with new** |
| `group` | folder of the result file (`windows`, `matched`, `linear`, ...), or `test_card` |
| `card` | kind of file: `readout`, `pair_errors`, `pair_period`, `test_card`, `few_label`, `forecast`, `frozen_share` (few-label probe table), `head_score` (a run's own class head), `target_fold` |
| `task` | `class`, `period`, `forecast:<task>`, `phase`, `retrieval`, `cost` |
| `metric` | `macro_f1`, `acc`, `rec10` (period within 10 %), `rec1`, `r2`, `med_dex`, `peak_10_strict`, `peak_10_alias`, `within_2`, `explained`, ... |
| `value` | the number |
| `std` | spread over the seeds or draws of the read-out. Not over pretraining seeds |
| `lo`, `hi` | 95 % range, when the file has one |
| `n_repeat` | how many read-out seeds or draws are behind `value` and `std` |
| `survey` | survey whose light curves were scored. `A\|B` for a number about a pair |
| `split` | `validation` or `test`: the stars that were scored |
| `window_days` | window length used to encode the light curves |
| `readout` | `mlp`, `linear`, `peak` (period layer, nothing fitted), `logistic`, `centroid`, `decoder`, `own head`, `none` |
| `pool` | how windows are pooled in the read-out (`mean`, `attn`, `linear`) |
| `fit_surveys` | surveys the read-out was fitted on |
| `fit_kind` | `own` (fitted on the scored surveys), `joined` (they are some of the fit surveys), `strict` (none of them is in the fit), `mixed` |
| `stars` | `all`, or `common` (only stars that are in every compared survey) |
| `subset` | part of the stars or points: a class group, labels per class, a time bin, a forecast baseline, a pair |
| `n` | number of stars or points scored |
| `smoke` | 1 if the file comes from a small trial run. Hide these by default |
| `commit` | code commit that wrote the file |
| `machine` | machine the file was collected on |
| `file` | the result file |
| `mtime` | when the file was written, UTC |
| `note` | labels that were not in the file and were taken from its name or from the run's defaults |

Two numbers may be compared only if these agree: `split_version`, `split`, `window_days`, `stars`,
`readout`, `pool`, `fit_kind`, `task`, `metric`, `subset`, and, for a fair row, `steps` and `train_surveys`.

To get one pretraining-seed average, group by everything but `seed`, `run`, `file`, `mtime`, `commit`,
`machine`, `note` and average `value`. The table does not do this itself.

## For the results page

`all.js` sets one global: `window.RESULTS = {columns: [{name, about}], rows: [{...}]}`. Every value in a
row is a string (an empty string means "none"). A page loads it with `<script src="all.js"></script>`, so
it works from disk with no server. `all.csv` holds the same rows.

What the page should do:
- Filters for every label column; `smoke = 1` hidden by default; `split_version = old` hidden by default.
- A pivot: choose the rows (for example `method`), the columns (for example `survey`) and one `metric`.
  Show the mean of `value` and the number of rows behind each cell.
- A warning on a cell whose rows differ in a label that must agree (the list above).
- Click a cell to see the rows behind it, with `file` and `note`.
- A bar or line chart of the current pivot.
- Copy the current pivot as a LaTeX table.

## Which runs belong to the paper (the column `paper`)

The rule is one file: `experiments/tables/paper_runs.json`. It is a list of `[pattern, group]` lines. The
pattern is matched against the run name; the first line that matches wins; a run that no line matches is
`history`. The column is filled when the tables are joined (`--merge`), so changing the rule needs no new
run of the collector on any machine, and no result file is touched.

| Group | What is in it |
|---|---|
| `main` | the fixed recipe `enc_ln4pact_s02_p2` and the three matched baselines (`bl_mae2`, `bl_romae2`, `bl_sup2`), on the three surveys or on ZTF, with their seeds |
| `few_label` | the fine-tuned runs (`ft_*2_zac`, `ft_*2_zac_ls*`) and the supervised model on a share of the labels |
| `variant` | the fixed recipe with one thing changed: `p2ts`, `p2k`, `p2d4`, `p2s`, other training surveys (`_union`, `_isect_*`) |
| `tuning` | runs that only chose a setting of a paper run (`ft_*_lr*`) |
| `history` | everything else: older recipes. Kept in the table, hidden on the page |

**For the results page:** show only rows where `paper` is not `history`, by default. Offer `paper` as a
filter, with a switch "show older runs" that is off at the start.
