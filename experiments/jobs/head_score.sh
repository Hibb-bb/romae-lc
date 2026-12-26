#!/bin/bash
#SBATCH --job-name=head-score
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=04:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The class head of supervised and fine-tuned runs, scored as trained (experiments.eval.head_score):
# the encoder with its own head on validation and test stars -> experiments/results/head_score/RUN.json.
# Submit from the repo root:   sbatch experiments/jobs/head_score.sh RUN [RUN ...]
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# The two latent caches of a run are made when they are missing (the test card makes the same ones).
# The #SBATCH lines are for the GH200 cluster; on another cluster change the account and partition.
#   VENV   the python environment (default .venv; without one, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    d=$(dirname "$ck")
    [ -f "$d/latents.pt" ] || python -m experiments.eval.encode --ckpt "$ck" --batch-size 64 --out "$d/latents.pt" || st=$?
    [ -f "$d/latents_test.pt" ] || python -m experiments.eval.encode --ckpt "$ck" --batch-size 64 --out "$d/latents_test.pt" --splits test || st=$?
    python -m experiments.eval.head_score --ckpt "$ck" || st=$?
done
echo "exit $st"
exit $st
