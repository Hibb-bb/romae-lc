#!/bin/bash
#SBATCH --job-name=period-recipe
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=01:30:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# Every period test of the plan for a few runs, model side, on VALIDATION stars (a recipe choice):
#   synthetic stars, whole light curves           (period_whole, LABEL syn)
#   few points of one 250-day window: ZTF, ASAS-SN and CSS (period_windows)
# then the tables of the runs side by side (period.score). The classical tools are not run here.
#   sbatch experiments/jobs/period_recipe.sh enc_ln2 enc_ln3 enc_ln3cd
# A model file that is there is made again; a points file that is there is read, so all runs share it.
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ $# -gt 0 ] || { echo "usage: sbatch experiments/jobs/period_recipe.sh RUN [RUN ...]"; exit 2; }
ROOT=${ROOT:-/projects/bfrf/data/PC_matches}
SYN=${SYN:-/projects/bfrf/hibb/synthetic/SYN-ZTF-v0}
SPLIT=validation
DIR=experiments/results/period_windows
ckpts=(); for r in "$@"; do ckpts+=("experiments/runs/$r/mae.pt"); done
NAME=$(IFS=_; echo "$*")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
st=0
echo "=== synthetic stars, whole light curves"
.venv/bin/python -m experiments.eval.period_whole --ckpts "${ckpts[@]}" --surveys ZTF --split $SPLIT --data "$SYN" --label syn || st=$?
models=(); for r in "$@"; do models+=("$DIR/model_${r}_avg_${SPLIT}_ZTF_syn_whole.parquet"); done
period/.venv/bin/python -m period.score "${models[@]}" --points "$DIR/points_${SPLIT}_ZTF_syn_whole.parquet" \
    --out "period/results/sparse_${SPLIT}_ZTF_syn_whole_${NAME}.json" || st=$?
for s in ZTF ASASSN CSS; do
    echo "=== few points, $s"
    .venv/bin/python -m experiments.eval.period_windows --ckpts "${ckpts[@]}" --surveys $s --split $SPLIT --norm points \
        --data "$ROOT/${s}xPC" --out-dir $DIR --points "$DIR/points_${SPLIT}_$s.parquet" --strict-points || st=$?
    models=(); for r in "$@"; do models+=("$DIR/model_${r}_${SPLIT}_$s.parquet"); done
    period/.venv/bin/python -m period.score "${models[@]}" --points "$DIR/points_${SPLIT}_$s.parquet" \
        --out "period/results/sparse_${SPLIT}_${s}_${NAME}.json" || st=$?
done
echo "exit $st"
exit $st
