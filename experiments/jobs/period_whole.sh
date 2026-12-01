#!/bin/bash
#SBATCH --job-name=period-whole
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# Whole light curves, model side (experiments.eval.period_whole): the points file with every point of
# every test star, and the candidates of the model with three rules to combine a star's windows.
# The time per star is end to end. Submit from the repo root:
#   sbatch experiments/jobs/period_whole.sh enc_o3_ph enc_j1
# Then the classical tools on the same points and the tables:
#   LABEL=whole BACKEND=gpu NIFTY_BACKEND=gpu sbatch period/jobs/points.sh
# Settings (environment): SURVEYS (default ZTF), SPLIT (default test), MAX_STARS, DATA, ARGS (extra flags).
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
source "${VENV:-.venv}/bin/activate"
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/period_whole.sh RUN [RUN ...]"; exit 2; fi
ckpts=()
for r in "$@"; do
    case "$r" in *.pt) ckpts+=("$r") ;; *) ckpts+=("experiments/runs/$r/mae.pt") ;; esac
done
args=(--ckpts "${ckpts[@]}" --surveys ${SURVEYS:-ZTF} --split "${SPLIT:-test}")
[ -n "${DATA:-}" ] && args+=(--data "$DATA")
[ -n "${MAX_STARS:-}" ] && args+=(--max-stars "$MAX_STARS")
[ -n "${LABEL:-}" ] && args+=(--label "$LABEL")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
st=0
python -m experiments.eval.period_whole "${args[@]}" ${ARGS:-} || st=$?
echo "exit $st"
exit $st
