#!/bin/bash
#SBATCH --job-name=period-pipeline
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=02:00:00
#SBATCH --output=period/logs/%x-%j.out
#SBATCH --error=period/logs/%x-%j.err
# The pipeline numbers on whole light curves (plan step 8): candidates, then a fine search.
#   1. the classical tools on the points file, if their file is not there yet (period.run_points, GPU)
#   2. period.pipeline on the classical file and the model files
# Submit from the repo root, AFTER experiments/jobs/period_whole.sh wrote the points and the model files:
#   sbatch period/jobs/pipeline.sh enc_ln3cd [RUN ...]
# Settings (environment): SPLIT (default validation), SURVEYS (default ZTF), RULE (avg), METHODS (classical
# methods, default nifty_ls,ls_double,pdm,mhaov), PIPE_ARGS (extra flags for period.pipeline).
set -uo pipefail
export OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1
SPLIT=${SPLIT:-validation}
TAG=${SURVEYS:-ZTF}_whole
DIR=experiments/results/period_windows
POINTS=$DIR/points_${SPLIT}_${TAG}.parquet
CLASSICAL=period/results/classical_${SPLIT}_${TAG}.parquet
[ -f "$POINTS" ] || { echo "STOP: no points file $POINTS"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -f "$CLASSICAL" ]; then
    period/.venv/bin/python -m period.run_points --points "$POINTS" --out "$CLASSICAL" --bands merge --backend gpu --nifty-backend gpu \
        --methods "${METHODS:-nifty_ls,ls_double,pdm,mhaov}" || { echo "STOP: the classical tools did not finish (rows so far in $CLASSICAL.parts; submit again to go on)"; exit 1; }
fi
models=()
for r in "$@"; do models+=("$DIR/model_${r}_${RULE:-avg}_${SPLIT}_${TAG}.parquet"); done
NAME=$(IFS=_; echo "$*")
st=0
.venv/bin/python -m period.pipeline "$CLASSICAL" "${models[@]}" --points "$POINTS" \
    --out "period/results/pipeline_${SPLIT}_${TAG}${NAME:+_$NAME}.json" ${PIPE_ARGS:-} || st=$?
echo "exit $st"
exit $st
