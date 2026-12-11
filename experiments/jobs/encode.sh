#!/bin/bash
#SBATCH --job-name=encode
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110g
#SBATCH --time=00:40:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The window latents of one or more runs (experiments.eval.encode), train and validation stars.
#   sbatch experiments/jobs/encode.sh RUN [RUN ...]
# Settings (environment):
#   DATA  the data folder (default /projects/bfrf/data/PC_matches/ZTFxPC; a checkpoint from the other
#         machine stores a path that does not exist here)
#   DEST  where the files go (default /work/hdd/bfrf/hibb/latents): DEST/RUN.pt and DEST/RUN.json
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
source .venv/bin/activate
DATA=${DATA:-/projects/bfrf/data/PC_matches/ZTFxPC}
DEST=${DEST:-/work/hdd/bfrf/hibb/latents}
mkdir -p "$DEST"
st=0
for r in "$@"; do
    python -m experiments.eval.encode --ckpt "experiments/runs/$r/mae.pt" --out "$DEST/$r.pt" --data "$DATA" \
        --splits train validation --workers 8 --device cuda || st=$?
done
echo "exit $st"
exit $st
