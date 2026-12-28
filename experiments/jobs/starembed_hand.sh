#!/bin/bash
#SBATCH --job-name=starembed_hand
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=48:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The hand-made feature row of the per-survey table with the StarEmbed pipeline
# (experiments.eval.starembed_hand: its feature code, its random forest, our stars and splits). CPU work only;
# the more cores the better (about 5 CPU seconds per band of a star, 510,000 of them in the five surveys:
# about 700 CPU hours). Submit from the repo root; on a cluster with CPU nodes, one job per survey is best:
#   sbatch --export=ALL,SETS=ZTF,PARTS=extract experiments/jobs/starembed_hand.sh       (and ASASSN, CSS, ...)
#   sbatch --export=ALL,PARTS=fit experiments/jobs/starembed_hand.sh                    (when all are done)
#   sbatch --export=ALL,MAX_ROWS=60 experiments/jobs/starembed_hand.sh                  (a quick smoke run)
# A job that runs out of time is submitted again: finished parts and files are not made again.
# The forests score TEST stars (settings picked on validation): the reference row, made once.
#
# Settings (environment):
#   SETS       the surveys (default "ZTF ASASSN CSS ATLAS LINEAR"; commas or spaces)
#   JOINED     the joined sets of the fit step (default "ZTF+ASASSN+CSS ATLAS+LINEAR")
#   PARTS      "extract fit" (default), or one of them
#   WORKERS    processes of the extract step (default: the job's CPUs)
#   DATA       the folder with ZTFxPC, ... (default: the shared new-split folder on Delta AI)
#   STAREMBED  a checkout of the StarEmbed repository (default: the one on Delta AI). The python
#              environment needs FATS (https://github.com/nabeelre/FATS, installed from a clone) and light_curve.
#   MAX_ROWS   rows per split for a smoke run;  RF_ARGS  extra flags of the fit step (e.g. "--skip-hpo")
#   VENV       the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
SETS=${SETS:-ZTF ASASSN CSS ATLAS LINEAR}; SETS=${SETS//,/ }
JOINED=${JOINED:-ZTF+ASASSN+CSS ATLAS+LINEAR}
PARTS=${PARTS:-extract fit}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}
ROWS=""; [ -n "${MAX_ROWS:-}" ] && ROWS="--max-rows $MAX_ROWS"
SE=""; [ -n "${STAREMBED:-}" ] && SE="--starembed $STAREMBED"
st=0
if [[ " $PARTS " == *" extract "* ]]; then
    for s in $SETS; do
        for sp in validation test train; do
            python -m experiments.eval.starembed_hand extract --set "$s" --split $sp --workers "$WORKERS" $ROWS $SE ${DATA:+--data-dir "$DATA"} || st=$?
        done
    done
fi
if [[ " $PARTS " == *" fit "* ]]; then
    for s in $SETS $JOINED; do
        if [ -f "experiments/results/starembed_hand/$s${MAX_ROWS:+_rows$MAX_ROWS}/results.json" ] && [ "${FORCE:-0}" != 1 ]; then echo "$s: result exists, skipped"; continue; fi
        OMP_NUM_THREADS=1 python -m experiments.eval.starembed_hand fit --set "$s" --n-jobs "$WORKERS" $ROWS $SE ${RF_ARGS:-} || st=$?
    done
fi
echo "exit $st"
exit $st
