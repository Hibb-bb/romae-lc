#!/bin/bash
#SBATCH --job-name=gaia-probe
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
# What does the latent of a star know? For one or more runs: the window latents of the train and validation
# stars (experiments.eval.encode; a file that exists is not made again), then the linear reads against the
# Gaia DR3 variability tables (experiments.eval.gaia_probe). Submit from the repo root.
#   sbatch experiments/jobs/gaia_probe.sh RUN [RUN ...]
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# -> DEST/NAME<TAG>.pt and experiments/results/gaia_probe/NAME<TAG>.json
# The Gaia tables are in /work/hdd/bfrf/hibb/gaia_vari (this machine only).
#
# Settings (environment):
#   DATA  the data folder (default /projects/bfrf/data/PC_matches/ZTFxPC, the old split). A run trained on the
#         new split needs DATA=/projects/bfrf/data/PC_matches_v2/ZTFxPC TAG=_v2: the read is fitted on the train
#         stars and scored on the validation stars, so the split must be the one the run was trained with.
#   TAG   added to the file names, so that old-split and new-split numbers never share a name
#   DEST  where the latents go (default /work/hdd/bfrf/hibb/latents)
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/projects/bfrf/data/PC_matches/ZTFxPC}
DEST=${DEST:-/work/hdd/bfrf/hibb/latents}
TAG=${TAG:-}
mkdir -p "$DEST"
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    name=$(basename "$(dirname "$ck")")$TAG
    echo "===== $name (data $DATA)"
    [ -f "$DEST/$name.pt" ] || python -m experiments.eval.encode --ckpt "$ck" --out "$DEST/$name.pt" --data "$DATA" \
        --splits train validation --workers 8 --device cuda || st=$?
    CUDA_VISIBLE_DEVICES= python -m experiments.eval.gaia_probe --latents "$DEST/$name.pt" --out "experiments/results/gaia_probe/$name.json" || st=$?
done
echo "exit $st"
exit $st
