#!/bin/bash
#SBATCH --job-name=few-label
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
# Classification with few labels on the frozen features of one or more runs (experiments.eval.few_label):
# 1 to 100 labels per class and all labels, 30 draws, the nearest class mean and logistic regression,
# macro F1 on the test stars. Rows: the mean window latent and the hand features. Submit from the repo root.
#   sbatch experiments/jobs/few_label.sh RUN [RUN ...]
# RUN is a run name under experiments/runs, or a folder that holds latents.pt and latents_test.pt
# (experiments/jobs/test_card.sh writes them). -> experiments/results/few_label/RUN[TAG]/
#
# Settings (environment):
#   FEW_ARGS   extra flags (e.g. "--class-map FILE", "--exclude-ids FILE", "--natural", "--draws 10")
#   TAG        added to the name of the result folder (e.g. _natural)
#   VENV       the python environment
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1 CUDA_VISIBLE_DEVICES=
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
st=0
for r in "$@"; do
    [ -d "$r" ] && dir=$r || dir=experiments/runs/$r
    name=$(basename "$dir")
    echo "===== $name"
    python -m experiments.eval.few_label --latents "$dir/latents.pt" --test-latents "$dir/latents_test.pt" \
        --out "experiments/results/few_label/$name${TAG:-}" ${FEW_ARGS:-} || st=$?
done
echo "exit $st"
exit $st
