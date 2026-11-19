#!/bin/bash
# Example 2: a real run on ZTFxPC with Slurm, step by step.
#
# What it shows
#   How to train the recipe experiments/recipes/enc_o3_ph.toml on the cluster, where the outputs
#   land, and how to get its test card and the summary table.
#
# How to run it (from the repo root, on a login node)
#   bash examples/02_train_real_run.sh             prints the steps, runs nothing
#   bash examples/02_train_real_run.sh check       checks that everything the run needs is there
#   bash examples/02_train_real_run.sh train       submits the training job (it also runs the test card)
#   bash examples/02_train_real_run.sh status      shows the queue, the last log lines, the run folder
#   bash examples/02_train_real_run.sh card        submits the test card alone (only needed to run it again)
#   bash examples/02_train_real_run.sh table       prints the summary table
#   RUN=enc_le1 bash examples/02_train_real_run.sh train     another recipe
#
# How long it takes
#   The script itself returns at once. The jobs take hours on one GPU. The job scripts ask for
#   12 hours (training) and 10 hours (test card). Check your own queue for the real time.
#
# What it writes
#   Nothing by itself. The jobs write:
#     experiments/logs/<job name>-<job id>.out and .err    the job logs
#     experiments/runs/enc_o3_ph/                          the run folder (see "status" below)
#     experiments/results/test_card/enc_o3_ph.json         the test card
#
# What you need
#   - The repo root as the working folder. The job scripts use paths from there.
#   - .venv in the repo root (uv sync --all-extras). Set VENV for another one.
#     The steps "check" and "table" call python themselves: activate the environment first.
#   - The Slurm account bfrf-dtai-gh and the partition ghx4. Both are set at the top of
#     experiments/jobs/train.sh and experiments/jobs/test_card.sh. Change them there, or give
#     sbatch --account=... --partition=... on the command line.
#   - The data at /projects/bfrf/data/PC_matches/ZTFxPC (the default of --data).
#   - experiments/runs/enc_j1/mae.pt. enc_o3_ph does not start from scratch: it continues enc_j1.
#   - A wandb login. The training job always passes --wandb.
set -euo pipefail

RUN=${RUN:-enc_o3_ph}
RECIPE=experiments/recipes/$RUN.toml
OUT=experiments/runs/$RUN
STEP=${1:-help}

[ -f "$RECIPE" ] || { echo "no $RECIPE: run this from the repo root, with RUN set to a recipe name"; exit 2; }

case "$STEP" in
check)
    # The recipe says what the run learns from. enc_o3_ph.toml is 5 lines; it extends from_j1.toml,
    # which extends enc_j1.toml, which extends base.toml. This prints all of them, the base first.
    python -c "from experiments.recipe import recipe_text; print(recipe_text('$RECIPE'))"
    # The warm start that the recipe names (jepa_init), if it names one.
    INIT=$(python -c "from experiments.recipe import read_recipe; print(read_recipe('$RECIPE').get('jepa_init') or '')")
    if [ -n "$INIT" ]; then
        [ -f "$INIT" ] && echo "ok: warm start $INIT" || echo "MISSING: $INIT (the run starts from this checkpoint)"
    fi
    DATA=/projects/bfrf/data/PC_matches/ZTFxPC
    [ -d "$DATA" ] && echo "ok: data $DATA" || echo "MISSING: $DATA"
    [ -f "${VENV:-.venv}/bin/activate" ] && echo "ok: ${VENV:-.venv}" || echo "MISSING: ${VENV:-.venv} (run: uv sync --all-extras)"
    ;;

train)
    # Slurm does not make the log folder. Without it the job fails at once.
    mkdir -p experiments/logs
    # One job: train, then the test card.
    #   --job-name   names the log files. Use the recipe name. (The wandb run is named after the run folder.)
    #   first argument of train.sh: a recipe name in experiments/recipes/, or the path of a .toml file.
    #   more arguments go to experiments.train and beat the recipe (for example: --steps 1000).
    sbatch --job-name="$RUN" experiments/jobs/train.sh "$RUN"
    #
    # What the job does:
    #   1. python -m experiments.train --recipe experiments/recipes/enc_o3_ph.toml --out experiments/runs/enc_o3_ph
    #      with the run settings --workers 8 --pin-memory --eval-every 2500 --ckpt-every 500
    #      --time-budget 40000 --wandb.
    #   2. Training saves last.pt every 500 steps. Every 2500 steps it runs the validation loss and
    #      the small probes. At the last step it writes mae.pt and the file DONE.
    #   3. When DONE is there, the job runs experiments/jobs/test_card.sh on mae.pt.
    #
    # A run that needs more than one job: the chain.
    #   BUDGET     seconds of training in one job (default 40000). Training stops there and keeps last.pt.
    #   MAX_LINKS  how many jobs the run may take (default 1). Each job queues the next one when it
    #              starts. The next job resumes from last.pt.
    #   EVAL=0     trains only, no test card.
    #   OUT        another run folder.
    # For example, two jobs of 24 hours each:
    #   sbatch --job-name=enc_le1 --time=24:00:00 --export=ALL,MAX_LINKS=2,BUDGET=84000 experiments/jobs/train.sh enc_le1
    # Keep BUDGET below the time limit of the job, with room for the test card in the last job.
    # To go on by hand after a time-out, submit the same line again: the run resumes from last.pt.
    ;;

status)
    squeue -u "$USER" || true
    # The newest log of this run.
    LOG=$(ls -t experiments/logs/"$RUN"-*.out 2>/dev/null | head -n 1 || true)
    [ -n "$LOG" ] && { echo "== $LOG"; tail -n 15 "$LOG"; } || echo "no log yet in experiments/logs/"
    # The run folder:
    #   args.json    every flag of the run          ladder.json  the time scales of the position encoding
    #   log.jsonl    one row per log step and per validation
    #   last.pt      the newest checkpoint, with the optimizer (a resume reads it)
    #   mae.pt       the final checkpoint: this is what the evaluation loads
    #   DONE         written when the last step is reached
    #   latents.pt, latents_test.pt   made by the test card
    echo "== $OUT"
    ls -l "$OUT" 2>/dev/null || echo "no run folder yet"
    [ -f "$OUT/DONE" ] && echo "finished: $(cat "$OUT/DONE")" || echo "not finished (no $OUT/DONE)"
    ;;

card)
    # The test card alone. The training job already runs it, so this is for a second try:
    # after a time-out, or with other settings. A card that is already in the JSON is skipped.
    #   RF=1            adds the random-forest reference
    #   PERIOD_PROBE=1  adds the period read-outs on validation
    #   CARD_ARGS       more flags for experiments.eval.test_card, for example "--cards class period" or "--force"
    # Several runs fit in one job: sbatch experiments/jobs/test_card.sh enc_o3_ph enc_o3_fcph
    [ -f "$OUT/mae.pt" ] || { echo "no $OUT/mae.pt: the run is not finished"; exit 1; }
    mkdir -p experiments/logs
    sbatch --job-name="card-$RUN" experiments/jobs/test_card.sh "$RUN"
    # The same by hand, inside a GPU session:
    #   python -m experiments.eval.test_card --run enc_o3_ph
    # It writes experiments/results/test_card/enc_o3_ph.json, after every card.
    ;;

table)
    # One row per run. The line under the table says which split each column is scored on.
    # This is quick and runs on the login node.
    python -m experiments.eval.summary --runs "$RUN"
    # Every run that has a card:   python -m experiments.eval.summary
    # Also as a file:              python -m experiments.eval.summary --csv table.csv
    ;;

help | *)
    # Print the header of this file.
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    ;;
esac
