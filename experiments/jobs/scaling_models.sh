#!/bin/bash
#SBATCH --job-name=scaling-models
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# Two runs that differ only in the input scaling (default enc_ln4k: standard, enc_ln4ka: asinh; trained on
# the NEW split), on the tests that do not depend on the unit of the brightness, on validation stars:
#   1. few points of one 250-day window: ZTF and ASAS-SN (new-split data), CSS (old data; stars
#      that the runs trained on must be dropped when the table is made)
#   2. the fair cross-survey table (experiments/jobs/xsurvey_fair.sh) on the new-split min2 data
#   sbatch experiments/jobs/scaling_models.sh           RUNS_DIR, RUNS, V2, OLD as below
# FIRST=1 also runs experiments/jobs/period_recipe.sh enc_ln2 enc_ln2c enc_ln2d enc_ln3cd before it.
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
RUNS_DIR=${RUNS_DIR:-/work/hdd/bfrf/hibb/scratch/hf_runs}
RUNS=${RUNS:-"enc_ln4k enc_ln4ka"}
V2=${V2:-/projects/bfrf/data/PC_matches_v2}
OLD=${OLD:-/projects/bfrf/data/PC_matches}
DIR=experiments/results/period_windows
st=0
if [ "${FIRST:-0}" = 1 ]; then
    bash experiments/jobs/period_recipe.sh enc_ln2 enc_ln2c enc_ln2d enc_ln3cd || st=$?
fi
ckpts=(); for r in $RUNS; do ckpts+=("$RUNS_DIR/$r/mae.pt"); done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for s in ZTF ASASSN; do
    echo "=== few points, $s (new split)"
    .venv/bin/python -m experiments.eval.period_windows --ckpts "${ckpts[@]}" --surveys $s --split validation --norm points \
        --data "$V2/${s}xPC" --out-dir $DIR --points "$DIR/points_validation_${s}_v2.parquet" --strict-points || st=$?
done
echo "=== few points, CSS (old data, the points file of the other runs)"
.venv/bin/python -m experiments.eval.period_windows --ckpts "${ckpts[@]}" --surveys CSS --split validation --norm points \
    --data "$OLD/CSSxPC" --out-dir $DIR --points "$DIR/points_validation_CSS.parquet" --strict-points || st=$?
echo "=== the fair cross-survey table (new split, validation)"
DATA="$V2/ZTF-ATLAS-ASASSN-min2" SPLIT=validation bash experiments/jobs/xsurvey_fair.sh "${ckpts[@]}" || st=$?
echo "exit $st"
exit $st
