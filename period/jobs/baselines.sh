#!/bin/bash
#SBATCH --job-name=period-baselines
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=12:00:00
#SBATCH --output=period/logs/%x-%j.out
#SBATCH --error=period/logs/%x-%j.err
# The classical period-finding baselines (period.run_baselines), then the tables (period.score).
# Submit from the repo root. The log folder must exist first:
#   mkdir -p period/logs
#   sbatch period/jobs/baselines.sh
#   SURVEYS="ZTF" METHODS=all sbatch period/jobs/baselines.sh
#   sbatch --array=0-7 period/jobs/baselines.sh          (8 jobs, each takes one eighth of the stars)
# After a job array, score all shards together:
#   period/.venv/bin/python -m period.score period/results/baselines_test_ZTF_shard*of8.parquet
#
# Settings (environment):
#   SURVEYS    surveys to use, with spaces: "ZTF", "ZTF ATLAS ASASSN" (default: every band)
#   METHODS    comma list, or "fast", or "all" (default all)
#   MAX_STARS  use only the first stars (default: all stars)
#   BACKEND    gpu or cpu (default gpu; falls back to cpu when the GPU check fails)
#   SHARD      I/N: take the stars whose index is I modulo N (default: the array task, else all)
#   SPLIT      train, validation or test (default test)
#   ROOT       the dataset folder (default: the min2 data, see period/run_baselines.py)
#   K          candidates per star and method (default 10)
#   OUT        the parquet file to write (default: a name in period/results/)
#   RUN_ARGS   extra flags for period.run_baselines (for example "--p-max 1000")
#   SCORE_ARGS extra flags for period.score (for example "--fold")
N=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N NUMBA_NUM_THREADS=$N PYTHONUNBUFFERED=1
source period/.venv/bin/activate

BACKEND=${BACKEND:-gpu}
NIFTY_BACKEND=$BACKEND
if [ "$BACKEND" = gpu ]; then
    # First: does the GPU work for both tools, on a tiny example?
    check=$(python -m period.check_gpu --shell)
    echo "$check"
    eval "$(echo "$check" | tail -n 1 | grep -E '^CUPERIOD_GPU=[01] NIFTY_GPU=[01]$')"
    if [ "${CUPERIOD_GPU:-0}" != 1 ]; then
        echo "FALL BACK: the GPU backend of cuPeriod does not run here. cuPeriod methods use the CPU."
        BACKEND=cpu
    fi
    if [ "${NIFTY_GPU:-0}" != 1 ]; then
        echo "FALL BACK: the cufinufft backend of nifty-ls does not run here. nifty-ls methods use the CPU."
        NIFTY_BACKEND=cpu
    fi
fi

if [ -z "${SHARD:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    SHARD="$SLURM_ARRAY_TASK_ID/$((SLURM_ARRAY_TASK_MAX + 1))"
fi
SPLIT=${SPLIT:-test}
TAG=$(echo "${SURVEYS:-all}" | tr ' ' '-')
if [ -z "${OUT:-}" ]; then
    OUT=period/results/baselines_${SPLIT}_${TAG}
    [ -n "${SHARD:-}" ] && OUT=${OUT}_shard${SHARD%/*}of${SHARD#*/}
    OUT=$OUT.parquet
fi

args=(--split "$SPLIT" --methods "${METHODS:-all}" --k "${K:-10}"
      --backend "$BACKEND" --nifty-backend "$NIFTY_BACKEND" --out "$OUT")
[ -n "${ROOT:-}" ] && args+=(--root "$ROOT")
[ -n "${SURVEYS:-}" ] && args+=(--surveys $SURVEYS)
[ -n "${MAX_STARS:-}" ] && args+=(--max-stars "$MAX_STARS")
[ -n "${SHARD:-}" ] && args+=(--shard "$SHARD")

st=0
python -m period.run_baselines "${args[@]}" ${RUN_ARGS:-} || st=$?
if [ $st = 0 ]; then
    python -m period.score "$OUT" --out "${OUT%.parquet}.json" ${SCORE_ARGS:-} || st=$?
fi
echo "exit $st"
exit $st
