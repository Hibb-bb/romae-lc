#!/bin/bash
#SBATCH --job-name=fc-win
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110g
#SBATCH --time=01:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The forecast card (the last 10 days of a window hidden) with several window lengths, on VALIDATION stars.
# Does a longer window, so more points before the hidden tail, give a better forecast?
#   sbatch experiments/jobs/forecast_windows.sh RUN [RUN ...]     (WINDOWS="250 500 1000 2000")
# Only a run trained on several window lengths (enc_ln2c, enc_ln3cd) can take the long ones.
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
source .venv/bin/activate
st=0
for r in "$@"; do
    python -m experiments.eval.card_forecast --ckpts "experiments/runs/$r/mae.pt" --data "${DATA:-/projects/bfrf/data/PC_matches/ZTFxPC}" \
        --split validation --n-stars "${N_STARS:-3000}" --stride 1.0 --window ${WINDOWS:-250 500 1000 2000} \
        --out "experiments/results/forecast_windows/$r.json" || st=$?
done
echo "exit $st"
exit $st
