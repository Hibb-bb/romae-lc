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
#   SURVEYS="ZTF" METHODS=all sbatch --array=0-7 period/jobs/baselines.sh
#   sbatch --array=0-7 period/jobs/baselines.sh          (8 jobs, each takes one eighth of the stars)
# After a job array, score all shards together:
#   period/.venv/bin/python -m period.score period/results/baselines_test_ZTF_shard*of8.parquet
#
# A job that is killed (time limit) loses at most the last 10 minutes: the rows are in
# OUT.parts/ (see period/io.py). Submit the same job again and it goes on from there.
#
# Time. On the CPU with 16 threads, every band: METHODS=all needs about 29 s per star, so
# about 41 h for the 5,133 test stars. That does not fit in the 12 h of one job. So when the
# cuPeriod methods run on the CPU, a job with slow methods must be split (--array, SHARD) or
# cut (MAX_STARS); otherwise the script stops at once. FORCE=1 runs it anyway (then submit it
# again until it is done). The speed on the GPU is not known yet: the run prints the hours
# that are left at the current rate, so look at the log after a few minutes.
#
# Settings (environment):
#   SURVEYS    surveys to use, with spaces: "ZTF", "ZTF ATLAS ASASSN" (default: every band)
#   METHODS    comma list, or "fast", or "all" (default fast; "all" adds the slow methods)
#   MAX_STARS  use only the first stars (default: all stars)
#   BACKEND    gpu or cpu (default gpu; falls back to cpu when the GPU check fails)
#   NIFTY_BACKEND, NIFTY_CHI2_BACKEND
#              gpu or cpu for nifty-ls with one term, and with two or three terms (default: BACKEND).
#              To go on with pieces of an older run that had nifty-ls on the CPU, set NIFTY_BACKEND=cpu.
#   SHARD      I/N: take the stars whose index is I modulo N (default: the array task, else all)
#   SPLIT      train, validation or test (default test)
#   ROOT       the dataset folder (default: the min2 data, see period/run_baselines.py)
#   K          candidates per star and method (default 10)
#   OUT        the parquet file to write (default: a name in period/results/)
#   RUN_ARGS   extra flags for period.run_baselines (for example "--p-max 1000")
#   SCORE_ARGS extra flags for period.score (for example "--fold")
#   FORCE      1: run slow methods on the CPU as one job anyway (see "Time" above)
N=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N NUMBA_NUM_THREADS=$N PYTHONUNBUFFERED=1
source period/.venv/bin/activate

BACKEND=${BACKEND:-gpu}
NIFTY_BACKEND=${NIFTY_BACKEND:-$BACKEND}
NIFTY_CHI2_BACKEND=${NIFTY_CHI2_BACKEND:-$NIFTY_BACKEND}
if [ "$BACKEND" = gpu ]; then
    # First: does the GPU work, on a tiny example? Three answers, one per part:
    # cuPeriod, nifty-ls with one term, nifty-ls with two or three terms. Each part falls back alone.
    check=$(python -m period.check_gpu --shell)
    echo "$check"
    eval "$(echo "$check" | tail -n 1 | grep -E '^CUPERIOD_GPU=[01] NIFTY_GPU=[01] NIFTY_CHI2_GPU=[01]$')"
    if [ "${CUPERIOD_GPU:-0}" != 1 ]; then
        echo "FALL BACK: the GPU backend of cuPeriod does not run here. cuPeriod methods use the CPU."
        BACKEND=cpu
    fi
    if [ "${NIFTY_GPU:-0}" != 1 ]; then
        echo "FALL BACK: the cufinufft backend of nifty-ls does not run here. nifty_ls and nifty_ls_mb use the CPU."
        NIFTY_BACKEND=cpu
    fi
    if [ "${NIFTY_CHI2_GPU:-0}" != 1 ]; then
        echo "FALL BACK: the cufinufft_chi2 backend of nifty-ls does not run here. Only nifty_ls_n2 and nifty_ls_n3 use the CPU."
        NIFTY_CHI2_BACKEND=cpu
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

METHODS=${METHODS:-fast}
if [ "$BACKEND" = cpu ] && [ -z "${SHARD:-}" ] && [ -z "${MAX_STARS:-}" ] && [ "${FORCE:-0}" != 1 ] \
        && echo ",$METHODS," | grep -qE ',(all|bls|bls_mb|stringlength|stringlength_mb|supersmoother|supersmoother_mb|mhaov_mb)[, ]'; then
    echo "STOP: METHODS=$METHODS has slow methods and the cuPeriod methods run on the CPU."
    echo "All methods need about 29 s per star on the CPU: about 41 h for the 5,133 test stars,"
    echo "more than the 12 h of this job. Do one of these and submit again:"
    echo "  sbatch --array=0-7 period/jobs/baselines.sh    (8 jobs of about 5 h)"
    echo "  METHODS=fast                                    (the fast methods only)"
    echo "  MAX_STARS=500                                   (fewer stars)"
    echo "  FORCE=1                                         (run anyway; submit again to go on)"
    echo "exit 2"
    exit 2
fi

args=(--split "$SPLIT" --methods "$METHODS" --k "${K:-10}"
      --backend "$BACKEND" --nifty-backend "$NIFTY_BACKEND" --out "$OUT")
[ "$NIFTY_CHI2_BACKEND" != "$NIFTY_BACKEND" ] && args+=(--nifty-chi2-backend "$NIFTY_CHI2_BACKEND")
[ -n "${ROOT:-}" ] && args+=(--root "$ROOT")
[ -n "${SURVEYS:-}" ] && args+=(--surveys $SURVEYS)
[ -n "${MAX_STARS:-}" ] && args+=(--max-stars "$MAX_STARS")
[ -n "${SHARD:-}" ] && args+=(--shard "$SHARD")

st=0
python -m period.run_baselines "${args[@]}" ${RUN_ARGS:-} || st=$?
if [ $st = 0 ]; then
    python -m period.score "$OUT" --out "${OUT%.parquet}.json" ${SCORE_ARGS:-} || st=$?
else
    echo "The run did not finish. Rows written so far are in $OUT.parts/ ."
    echo "Submit the same job again to go on. To score what is there now:"
    echo "  period/.venv/bin/python -m period.score $OUT.parts"
fi
echo "exit $st"
exit $st
