#!/bin/bash
#SBATCH --job-name=pwhole-mix
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# Which window lengths help at inference? One run (default enc_ln2c), the whole-light-curve period
# benchmark once per mix of window lengths. The run's own window (250 days) is always in the mix.
# Each mix gets its own label, so its files do not replace the files of the run's default mix.
#   sbatch experiments/jobs/period_whole_mixes.sh [RUN]
#   SPLIT (default validation), DATA (default the ZTF set of this machine)
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
source "${VENV:-.venv}/bin/activate"
RUN=${1:-enc_ln2c}
DATA=${DATA:-/projects/bfrf/data/PC_matches/ZTFxPC}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
st=0
for mix in "w250:0" "w250_500:500" "w250_1000:1000" "w250_2000:2000" "w250_500_1000:500 1000" "w250_1000_2000:1000 2000"; do
    label=${mix%%:*}; lengths=${mix#*:}
    echo "=== $label (--windows $lengths)"
    python -m experiments.eval.period_whole --ckpts "experiments/runs/$RUN/mae.pt" --surveys ZTF --split "${SPLIT:-validation}" \
        --data "$DATA" --label "$label" --windows $lengths || st=$?
done
echo "exit $st"
exit $st
